"""P3 — 대본 생성.

팩트카드만 보고 쓴다. 원문 기사를 주지 않는다 — 주면 세상 지식으로 카드 밖 내용을
채우고, 그 경로는 검증되지 않는다.

생성하는 것
  - FOLLOWUP_Q / ANSWER 전부
  - BRIDGE_Q 의 headline / question 파트 (기사 사실을 담으므로 J1 소관)

`recap` / `bridge` 는 P4b가 만든다. 첫 꼭지에는 그 둘이 없고, 그래서 첫 꼭지의
headline 이 곧 레퍼런스의 `lead_summary` 다 (docs/README.md 9번).

숫자는 문자 표기로 쓴다 (`4조3363억원`). 한글 읽기 변환은 P5 전용.

검사를 두 층으로 나눈다
----------------------
참고 레퍼런스(라디오 뉴스 브리핑 5편)의 측정치는 **도달하고 싶은 형태**이지
맞춰야 하는 규격이 아니다. 길이 밴드를 하드 게이트로 걸면 팩트가 적은 꼭지에서
길이를 채우려는 압력이 생기는데, 그게 바로 이 파이프라인이 피하려는 실패 모드다.

    하드   사실성·구조에 걸린 것. 재작성 루프를 돈다
           없는 카드 참조 · 한자 · 큰따옴표 · 금지 상대날짜 · 인용 불일치
           · 귀속 누락 · ANSWER_LEAK · 화자 교대 · 쌍 수

    리포트 레퍼런스 측정치에서 벗어난 것. 쌓아서 보고 프롬프트를 고친다
           턴 길이 · `네/맞습니다` 시작 비율 · 질문 유형 반복 · 리액션 횟수

"길이는 목표가 아니라 결과값"과 같은 계열의 결정이다.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .. import prompts
from ..contracts import (
    BridgeParts,
    FactSet,
    Part,
    Segment,
    Turn,
    Violation,
)
from ..providers import LLMProvider, LLMRequest
from ..text import checks
from ..text.autofix import autofix
from ..text.dates import find_forbidden_relative
from ..text.jsonish import parse_object

# ── 레퍼런스 측정치 (P10~P90). 리포트 기준이고 게이트가 아니다 ──────────

#: 레퍼런스의 LEAD_Q·BRIDGE_Q 밴드(130~240자)는 **4파트가 모두 붙은** 턴의 측정치다.
#: P3 시점에는 ③headline + ④question 둘뿐이고 ①recap·②bridge 는 P4b가 나중에 붙인다.
#: 완성 턴 기준으로 재면 P3 출력이 항상 밴드 아래로 떨어진다 — 측정 대상이 다르다.
#: 레퍼런스에서 ①은 1문장, ②는 0~2문장이므로 그만큼을 뺀 범위를 쓴다.
#: 완성 턴 길이는 P4c가 조립 후에 본다.
TURN_CHAR_BANDS = {
    "LEAD_Q": (70, 170),
    "BRIDGE_Q": (70, 170),
    "FOLLOWUP_Q": (28, 78),
    "ANSWER": (140, 270),
}

#: P4c가 조립을 마친 뒤 쓸 완성 턴 밴드. 레퍼런스 측정치 그대로다.
ASSEMBLED_CHAR_BANDS = {
    "LEAD_Q": (130, 240),
    "BRIDGE_Q": (130, 230),
}

#: 리포터 답변이 이 말로 시작하는 비율의 상한. 넘으면 기계처럼 들린다.
AFFIRMATIVE_OPENERS = ("네", "맞습니다", "그렇습니다", "정확합니다", "그렇지 않습니다")
AFFIRMATIVE_RATIO = 0.5

#: 앵커의 평가성 리액션. 꼭지당 1회까지.
REACTIONS = (
    "고무적",
    "인상적",
    "아찔",
    "심각",
    "흥미롭",
    "만만치 않",
    "놀랍",
    "다행",
    "우려스럽",
)

#: 질문 유형. 한 꼭지에서 같은 유형을 반복하지 않는다.
QUESTION_KINDS = {
    "규모": ("얼마나", "어느 정도", "규모", "수준인가"),
    "배경": ("배경", "이유", "왜", "원인"),
    "내용": ("구체적으로", "어떤 내용", "무엇입니까", "무엇인가"),
    "반응": ("반응", "평가", "우려", "비판", "입장은"),
    "전망": ("전망", "앞으로", "향후", "계획"),
}

#: 근거 없이 물을 수 없는 질문 유형. 의견 카드가 없으면 리포터가 답할 수 없다.
#: requirements_from_reference C-6 — 교내 기사에는 반론·전문가 평가가 거의 없다.
OPINION_DEPENDENT = ("반응",)

#: 방송 주체 혼동. 기사를 쓴 신문과 방송하는 곳은 다른 조직이다.
OUTLET_SELF = re.compile(r"우리신문|본지|저희 신문")

#: 서술형 질문 허용 어미. 레퍼런스 141개 중 7개가 이 형태다.
STATEMENT_QUESTION = re.compile(r"(해주시죠|들었는데요|들었습니다|하는데요|라고요)[.?]?\s*$")

#: 하드 게이트 대상 코드. 나머지는 리포트다.
HARD_CODES = frozenset(
    {
        "PHANTOM_FACT_ID",
        "CHARSET_HANJA",
        "QUOTE_STYLE",
        "FORBIDDEN_RELATIVE_DATE",
        "QUOTE_NOT_COPIED",
        "UNATTRIBUTED_OPINION",
        "ANSWER_LEAK",
        "SPEAKER_ORDER",
        "PAIR_COUNT",
        "NAME_NOT_INTRODUCED",
        "OUTLET_SELF_REFERENCE",
        "QUESTION_WITHOUT_OPINION",
        "EMPTY_TEXT",
    }
)


@dataclass
class ScriptReport:
    """P3 출력 검사 결과.

    하드와 리포트를 한 리스트에 담고 코드로 가른다. 분류를 바꿀 때 검사 코드를
    건드리지 않기 위해서다 — J1이 판정과 집계를 가른 것과 같은 이유다.
    """

    article_ref: str
    attempt: int = 1
    findings: list[checks.Finding] = field(default_factory=list)
    affirmative_ratio: float = 0.0
    reaction_count: int = 0
    repeated_question_kinds: list[str] = field(default_factory=list)
    model: str | None = None
    prompt_digest: str | None = None

    @property
    def hard(self) -> list[checks.Finding]:
        return [f for f in self.findings if f.code in HARD_CODES]

    @property
    def soft(self) -> list[checks.Finding]:
        return [f for f in self.findings if f.code not in HARD_CODES]

    def passed(self) -> bool:
        """하드 게이트만 본다. 리포트 항목으로 재작성을 돌리지 않는다."""
        return not self.hard

    def violations(self) -> list[Violation]:
        """재작성 단계로 넘길 지시. 하드만 넘긴다."""
        return [
            Violation(
                turn_uid=f.turn_uid,
                question_id="Q1",
                span=f.detail[:200],
                instruction=INSTRUCTIONS.get(f.code, f.detail),
            )
            for f in self.hard
        ]

    def summary(self) -> str:
        bits = []
        if self.hard:
            bits.append(f"하드 {len(self.hard)}건: " + ", ".join(sorted({f.code for f in self.hard})))
        if self.soft:
            bits.append(f"리포트 {len(self.soft)}건")
        return " · ".join(bits) or "이상 없음"


#: 재작성 지시문. 코드가 템플릿으로 만든다 — 프롬프트를 건드리지 않고 정책을 바꾼다.
INSTRUCTIONS = {
    "PHANTOM_FACT_ID": "팩트카드에 없는 id를 근거로 달았습니다. 카드에 있는 내용만 쓰십시오.",
    "CHARSET_HANJA": "한자를 한글로 바꾸십시오. TTS가 읽지 못합니다.",
    "QUOTE_STYLE": "큰따옴표를 작은따옴표로 바꾸십시오.",
    "FORBIDDEN_RELATIVE_DATE": (
        "`어제`·`전날`·`현재 N일` 같은 상대 표현을 쓰지 말고 카드의 날짜를 그대로 쓰십시오."
    ),
    "QUOTE_NOT_COPIED": "인용문을 카드의 글자 그대로 복사하십시오. 조사·어미를 다듬지 마십시오.",
    "UNATTRIBUTED_OPINION": "의견을 쓸 때는 카드의 발화자를 붙이십시오.",
    "ANSWER_LEAK": "질문이 자기가 묻는 사실을 미리 말했습니다. 그 내용을 답변으로 옮기십시오.",
    "NAME_NOT_INTRODUCED": "인물을 처음 언급할 때 소속·이름·직함을 모두 쓰십시오.",
    "OUTLET_SELF_REFERENCE": (
        "방송하는 곳과 기사를 쓴 신문은 다른 조직입니다. 카드의 발화자를 쓰십시오."
    ),
    "QUESTION_WITHOUT_OPINION": (
        "의견 카드가 없어 반응·평가를 물을 수 없습니다. 사실을 묻는 질문으로 바꾸십시오."
    ),
    "EMPTY_TEXT": "빈 문장이 있습니다.",
}


# ── 렌더링 ────────────────────────────────────────────────────────────


def render_cards(facts: FactSet) -> str:
    """P3에게 보여줄 카드. 인용이 있으면 복사 대상임을 명시한다."""
    lines = []
    for card in facts.cards:
        head = f"[{card.fact_id}] ({card.type})"
        if card.speaker:
            head += f" 발화자: {card.speaker}"
        body = [head, card.text]
        if card.quote:
            body.append(f"  인용(글자 그대로 복사): {card.quote}")
        if card.absolute_dates:
            body.append("  날짜: " + ", ".join(d.isoformat() for d in card.absolute_dates))
        lines.append("\n".join(body))
    return "\n\n".join(lines)


def render_plan(outline: dict) -> str:
    """진행 계획. 각 쌍이 무엇을 다루고 무엇을 묻는지."""
    lines = [
        "도입에서 소개할 근거: " + ", ".join(outline["intro"]["fact_ids"]),
    ]
    if focus := outline["intro"].get("focus"):
        lines.append(f"  초점: {focus}")
    for i, beat in enumerate(outline["beats"], start=1):
        lines.append(f"\n{i}번째 쌍 ({beat['beat_id']})")
        lines.append("  설명할 카드: " + ", ".join(beat["fact_ids"]))
        lines.append("  묻는 사실: " + ", ".join(beat["asks_about"]))
        if beat.get("focus"):
            lines.append(f"  초점: {beat['focus']}")
    return "\n".join(lines)


def headline_rule(is_lead: bool) -> str:
    """첫 꼭지의 headline 은 더 넓게 쓴다.

    설계 문서(p4_merge.md 3.1)는 첫 기사에 `lead_summary` 라는 별도 필드를 두고
    "P3 시점에는 어느 기사가 첫 번째인지 모르므로 모두 생성하고 P4c가 하나만 쓴다"고
    했다. **그 전제가 틀렸다** — 순서는 사용자가 정해 manifest 에 들어오고
    `Article.order` 로 여기까지 온다.

    그래서 별도 필드를 만들지 않고 첫 꼭지 headline 을 2~3문장으로 쓴다.
    버려질 요약을 J1이 판정하는 낭비도, 건너뛰어서 생기는 검증 구멍도 없다.
    """
    if is_lead:
        return (
            "이 꼭지는 **에피소드의 첫 소식**입니다. 2~3문장으로 쓰고, "
            "청취자가 이 소식의 크기를 먼저 알 수 있게 하십시오."
        )
    return "1~2문장으로 쓰십시오."


def opinion_rule(facts: FactSet) -> str:
    """의견 카드 유무를 프롬프트에 명시한다.

    "의견이 없으면 묻지 마라"를 추상적으로 적으면 모델이 판단해야 한다.
    유무를 코드가 알려주면 판단할 일이 없어진다.
    """
    opinions = facts.of_type("OPINION")
    if not opinions:
        return (
            "이 꼭지에는 의견 카드가 **없습니다.** 반응·평가·우려를 묻는 질문을 "
            "만들지 마십시오. 사실만 묻습니다."
        )
    speakers = sorted({c.speaker for c in opinions if c.speaker})
    return f"이 꼭지의 의견 카드 발화자: {', '.join(speakers)}"


# ── 응답 → 턴 ─────────────────────────────────────────────────────────


def _text_of(raw: object, key: str = "text") -> str:
    if isinstance(raw, dict):
        return str(raw.get(key, "")).strip()
    if isinstance(raw, str):
        return raw.strip()
    return ""


def _id_list(raw: object, key: str, known: set[str]) -> tuple[list[str], list[str]]:
    """(실재하는 id, 없는 id). 없는 id를 조용히 버리지 않는다."""
    values = raw.get(key) if isinstance(raw, dict) else None
    good: list[str] = []
    bad: list[str] = []
    if isinstance(values, list):
        for item in values:
            if not isinstance(item, str):
                continue
            fid = item.strip()
            if fid in known and fid not in good:
                good.append(fid)
            elif fid and fid not in known and fid not in bad:
                bad.append(fid)
    return good, bad


def build_segment(
    payload: dict,
    facts: FactSet,
    outline: dict,
    *,
    order: int,
    is_lead: bool,
) -> tuple[Segment, list[str]]:
    """모델 응답을 Segment로. 없는 fact_id는 모아서 돌려준다.

    turn_uid 는 위치에서 결정론적으로 만든다. 재생성해도 바뀌지 않아야 재시도 이력과
    사람 라벨이 어긋나지 않는다 (architecture.md 4장).
    """
    ref = facts.article_ref
    known = {c.fact_id for c in facts.cards}
    phantom: list[str] = []

    head_ids, bad = _id_list(payload.get("headline"), "fact_ids", known)
    phantom += bad
    if not head_ids:
        # headline 은 계약상 fact_ids 가 필수다. 비면 아웃라인 선언으로 채운다 —
        # 선언은 P2b가 이미 했고, 그래서 intro_strict 를 켤 수 있다.
        head_ids = list(outline["intro"]["fact_ids"])

    premise, bad = _id_list(payload.get("question"), "premise_fact_ids", known)
    phantom += bad

    first_beat = outline["beats"][0] if outline["beats"] else {"asks_about": []}
    turns: list[Turn] = [
        Turn(
            turn_uid=f"{ref}.T001",
            article_ref=ref,
            speaker="ANCHOR",
            role="LEAD_Q" if is_lead else "BRIDGE_Q",
            origin="P3",
            text="",  # P4c가 parts를 이어 붙인다
            parts=BridgeParts(
                headline=Part(
                    text=_text_of(payload.get("headline")), origin="P3", fact_ids=head_ids
                ),
                question=Part(text=_text_of(payload.get("question")), origin="P3"),
            ),
            premise_fact_ids=premise,
            asks_about=list(first_beat.get("asks_about", [])),
        )
    ]

    raw_pairs = payload.get("pairs")
    raw_pairs = raw_pairs if isinstance(raw_pairs, list) else []
    for i, raw in enumerate(raw_pairs):
        beat = outline["beats"][i] if i < len(outline["beats"]) else {"asks_about": []}
        if i > 0:
            followup = raw.get("followup") if isinstance(raw, dict) else None
            f_premise, bad = _id_list(followup, "premise_fact_ids", known)
            phantom += bad
            turns.append(
                Turn(
                    turn_uid=f"{ref}.T{len(turns) + 1:03d}",
                    article_ref=ref,
                    speaker="ANCHOR",
                    role="FOLLOWUP_Q",
                    origin="P3",
                    text=_text_of(followup),
                    premise_fact_ids=f_premise,
                    asks_about=list(beat.get("asks_about", [])),
                )
            )
        answer = raw.get("answer") if isinstance(raw, dict) else None
        a_ids, bad = _id_list(answer, "fact_ids", known)
        phantom += bad
        turns.append(
            Turn(
                turn_uid=f"{ref}.T{len(turns) + 1:03d}",
                article_ref=ref,
                speaker="REPORTER",
                role="ANSWER",
                origin="P3",
                text=_text_of(answer),
                fact_ids=a_ids,
            )
        )

    segment = Segment(
        segment_id=f"S{order:02d}",
        article_ref=ref,
        order=order,
        topic_label=outline.get("topic_label", ""),
        topic_label_origin=outline.get("topic_label_origin", "llm_shortened"),
        turns=turns,
    )
    return segment, phantom


def apply_autofix(segment: Segment) -> tuple[Segment, list[checks.Finding]]:
    """고치는 방법이 하나뿐인 것은 코드가 고친다 — 따옴표, `이날 `.

    검사·J1 **앞에서** 적용한다. J1은 고친 텍스트를 판정하므로 통과 사실이 그대로
    유효하다. 적용 사실은 리포트 항목(soft)으로 남긴다 — 무엇을 고쳤는지는 보여야 한다.
    """
    findings: list[checks.Finding] = []

    def fix(uid: str, text: str) -> str:
        fixed, applied = autofix(text)
        findings.extend(checks.Finding(code, uid, text[:60]) for code in applied)
        return fixed

    turns = []
    for turn in segment.turns:
        update: dict = {"text": fix(turn.turn_uid, turn.text)}
        if turn.parts:
            parts = {}
            for name in ("headline", "question"):
                part = getattr(turn.parts, name)
                if part is not None:
                    parts[name] = part.model_copy(update={"text": fix(turn.turn_uid, part.text)})
            update["parts"] = turn.parts.model_copy(update=parts)
        turns.append(turn.model_copy(update=update))
    return segment.model_copy(update={"turns": turns}), findings


# ── 검사 ──────────────────────────────────────────────────────────────


def part_texts(turn: Turn) -> list[str]:
    """검사 대상 문자열. parts가 있으면 part 단위로 본다."""
    if turn.parts:
        return [
            p.text
            for p in (turn.parts.recap, turn.parts.bridge, turn.parts.headline, turn.parts.question)
            if p and p.text
        ]
    return [turn.text] if turn.text else []


def question_kind(text: str) -> str | None:
    for kind, needles in QUESTION_KINDS.items():
        if any(n in text for n in needles):
            return kind
    return None


def drop_unanswerable_pairs(segment: Segment, outline: dict) -> tuple[Segment, dict, list[str]]:
    """본문이 빈 후속 질문과 그 답변을, 대응하는 beat 까지 함께 덜어낸다.

    같은 자리가 반복해서 비는 것은 다시 써서 풀리는 문제가 아니다. 물을 거리가 없는
    beat가 배치에 들어 있는 것이고, 그 제약이 그대로인 한 모델은 다시 써도 같은 자리를
    비운다 — 실측 A03이 3회 모두 그랬다(F06과 F08이 같은 행사였다).

    배치 쪽에서 미리 막을 길이 없어서 여기서 받는다. 어휘 유사도로는 이 중복이 안 잡힌다:
    A03의 두 카드는 0.09로 그 기사 안에서 3위 안에도 못 들고, 통과한 A01의 최고치가
    0.208이다. 임계값을 어디에 둬도 멀쩡한 기사를 먼저 자른다.

    **beat를 같이 빼는 것이 핵심이다.** 쌍만 빼면 예산과 어긋나 PAIR_COUNT 가 걸리고,
    살린 의미가 없어진다. 쌍 i 는 beats[i] 에 대응한다.

    **덜어내는 것은 FOLLOWUP_Q 뿐이다.** 도입(LEAD_Q·BRIDGE_Q)은 꼭지의 입구라
    없으면 꼭지가 성립하지 않고, 비어 있다면 그건 다른 문제다.

    Returns:
        덜어낸 꼭지, 줄어든 배치, 뺀 턴의 uid 목록. 뺄 것이 없으면 원본 그대로다.
    """
    turns = list(segment.turns)
    removed: list[str] = []
    dropped_beats: set[int] = set()
    keep: list[Turn] = []
    pair = -1
    index = 0
    while index < len(turns):
        turn = turns[index]
        if turn.role in {"LEAD_Q", "BRIDGE_Q", "FOLLOWUP_Q"}:
            pair += 1
        follows = turns[index + 1] if index + 1 < len(turns) else None
        if turn.role == "FOLLOWUP_Q" and not part_texts(turn):
            removed.append(turn.turn_uid)
            dropped_beats.add(pair)
            index += 1
            # 답이 붙어 있으면 같이 뺀다. 질문만 빼면 답변이 허공에 뜬다.
            if follows is not None and follows.role == "ANSWER":
                removed.append(follows.turn_uid)
                index += 1
            continue
        keep.append(turn)
        index += 1

    if not removed:
        return segment, outline, []

    beats = [b for i, b in enumerate(outline.get("beats", [])) if i not in dropped_beats]
    trimmed_outline = dict(outline, beats=beats, pairs=len(beats))
    return segment.model_copy(update={"turns": keep}), trimmed_outline, removed


def verify(
    segment: Segment,
    facts: FactSet,
    outline: dict,
    *,
    phantom: list[str] | None = None,
    attempt: int = 1,
) -> ScriptReport:
    """결정론 검사. 정답이 코드로 알려진 것을 Judge에게 묻지 않는다."""
    report = ScriptReport(article_ref=segment.article_ref, attempt=attempt)
    add = report.findings.append

    for fid in phantom or []:
        add(checks.Finding("PHANTOM_FACT_ID", segment.turns[0].turn_uid, f"없는 카드: {fid}"))

    has_opinion = bool(facts.of_type("OPINION"))
    # 닫힌 세계 전체를 비교 대상으로 둔다 — 인용 원문과 카드 본문 모두.
    quotable = [c.quote for c in facts.quotable() if c.quote] + [c.text for c in facts.cards]
    answers: list[str] = []
    kinds: list[str] = []
    reactions = 0

    for turn in segment.turns:
        texts = part_texts(turn)
        if not texts:
            add(checks.Finding("EMPTY_TEXT", turn.turn_uid, f"{turn.role} 본문이 비었습니다"))
            continue
        whole = " ".join(texts)

        for text in texts:
            report.findings.extend(checks.check_charset(turn.turn_uid, text))
            report.findings.extend(checks.check_quote_style(turn.turn_uid, text))
            if hits := find_forbidden_relative(text):
                add(
                    checks.Finding(
                        "FORBIDDEN_RELATIVE_DATE",
                        turn.turn_uid,
                        f"금지 상대 표현: {', '.join(sorted(set(hits)))}",
                    )
                )
            if OUTLET_SELF.search(text):
                add(checks.Finding("OUTLET_SELF_REFERENCE", turn.turn_uid, "방송 주체 혼동"))

        if turn.role == "ANSWER":
            answers.append(whole)
            _check_attribution(turn, facts, whole, add)
            _check_quotes(turn, quotable, whole, add)
        else:
            if turn.leaks_answer():
                overlap = set(turn.premise_fact_ids) & set(turn.asks_about)
                add(
                    checks.Finding(
                        "ANSWER_LEAK",
                        turn.turn_uid,
                        f"전제와 묻는 사실이 겹칩니다: {', '.join(sorted(overlap))}",
                    )
                )
            if kind := question_kind(whole):
                kinds.append(kind)
                if kind in OPINION_DEPENDENT and not has_opinion:
                    add(
                        checks.Finding(
                            "QUESTION_WITHOUT_OPINION",
                            turn.turn_uid,
                            f"의견 카드 없이 {kind} 질문",
                        )
                    )
            if any(r in whole for r in REACTIONS):
                reactions += 1

        _check_length(turn, whole, add)

    named = [(t.turn_uid, " ".join(part_texts(t))) for t in segment.turns]
    report.findings.extend(checks.check_name_introduction(named))
    report.findings.extend(_check_structure(segment, outline))

    report.reaction_count = reactions
    if reactions > 1:
        add(checks.Finding("TOO_MANY_REACTIONS", segment.turns[0].turn_uid, f"{reactions}회"))

    if answers:
        affirmative = sum(1 for a in answers if a.lstrip().startswith(AFFIRMATIVE_OPENERS))
        report.affirmative_ratio = affirmative / len(answers)
        if report.affirmative_ratio > AFFIRMATIVE_RATIO:
            add(
                checks.Finding(
                    "AFFIRMATIVE_OPENER_RATIO",
                    segment.turns[0].turn_uid,
                    f"{report.affirmative_ratio:.0%} 가 `네/맞습니다` 로 시작",
                )
            )

    report.repeated_question_kinds = sorted({k for k in kinds if kinds.count(k) > 1})
    for kind in report.repeated_question_kinds:
        add(checks.Finding("REPEATED_QUESTION_KIND", segment.turns[0].turn_uid, kind))

    return report


def _check_attribution(turn: Turn, facts: FactSet, text: str, add) -> None:
    """의견을 썼으면 발화 주체가 문장에 있어야 한다.

    주체 없는 평가문은 방송사 판단이 된다. 이름 두 글자가 본문에 있는지만 본다 —
    문장 구조 판단은 J1 Q3 소관이고, 여기서는 아예 없는 경우만 잡는다.
    """
    for fid in turn.fact_ids:
        card = facts.by_id(fid)
        if not card or not card.needs_attribution or not card.speaker:
            continue
        if not _speaker_present(card.speaker, text):
            add(
                checks.Finding(
                    "UNATTRIBUTED_OPINION",
                    turn.turn_uid,
                    f"{fid} 의견에 발화자({card.speaker})가 없습니다",
                )
            )


def _speaker_present(speaker: str, text: str) -> bool:
    """풀네임이든 축약형이든 발화자가 문장에 나오는가.

    축약형 검사를 느슨하게 잡으면 안 된다. `성 + 아무 한글`로 두면
    `필요한 상황입니다` 의 `한 상황입니` 가 `한국…` 의 축약형으로 잡혀,
    귀속이 아예 없는 문장이 통과한다. 그래서 **성 + 그 사람의 직함**만 인정한다.
    """
    tokens = re.sub(r"\(.*?\)", "", speaker).split()
    if not tokens:
        return False

    for token in tokens:
        if len(token) >= 2 and token in text:
            return True

    # `황인성 … 사무총장` → `황 사무총장`
    surname, title = tokens[0][0], tokens[-1]
    if len(title) >= 2 and re.search(rf"{re.escape(surname)}\s*{re.escape(title)}", text):
        return True
    return False


def quoted_spans(text: str, *, minimum: int = 2) -> list[str]:
    """따옴표 안의 글자들. **짝을 세어** 뽑는다.

    정규식 `'([^']{6,})'` 로는 안 된다. 짧은 항목이 섞이면 짝이 어긋난다.

        '역동전'뿐만 아니라 학술 행사인 '감동제'

    `역동전`(3자)이 최소 길이에 못 미쳐 건너뛰어지고, 그 다음부터 맞추면 앞 인용의
    **닫는** 따옴표와 뒤 인용의 **여는** 따옴표가 짝이 된다 — 인용이 아니라
    인용 사이를 검사하게 된다. 그래서 위치를 세어 순서대로 짝짓는다.
    """
    positions = [i for i, ch in enumerate(text) if ch == "'"]
    spans = []
    for opener, closer in zip(positions[::2], positions[1::2]):
        fragment = text[opener + 1 : closer].strip()
        if len(fragment) >= minimum:
            spans.append(fragment)
    return spans


def _check_quotes(turn: Turn, allowed: list[str], text: str, add) -> None:
    """따옴표 안의 글자를 닫힌 세계에서 복사했는가.

    인용은 복사 강제이므로 문자열 대조가 작동한다. 다만 비교 대상을 카드의 `quote`
    필드로 한정하면 **오탐이 난다** — 한국어 기사는 작은따옴표를 직접 인용뿐 아니라
    제목·강조에도 쓴다.

        '직무발명제도 개선 및 활성화 방안'을 발표했습니다   ← 정책 이름
        ‘역동전’은 고운위가 주관했다                      ← 행사 이름

    그래서 묻는 것을 바꿨다. "어느 카드의 인용과 같은가"가 아니라
    **"카드 어딘가에 그 글자가 있는가"** 다. 지어낸 인용은 여전히 걸리고,
    카드에서 베껸 이름은 통과한다.
    """
    for fragment in quoted_spans(text):
        if any(fragment in source for source in allowed):
            continue
        add(
            checks.Finding(
                "QUOTE_NOT_COPIED",
                turn.turn_uid,
                f"카드에 없는 인용입니다: '{fragment[:40]}'",
            )
        )


def _check_length(turn: Turn, text: str, add) -> None:
    """레퍼런스 밴드 밖이면 리포트. 게이트가 아니다 —
    길이를 하드로 걸면 팩트가 적은 꼭지에서 채우려는 압력이 생긴다."""
    band = TURN_CHAR_BANDS.get(turn.role)
    if not band:
        return
    lo, hi = band
    if not lo <= len(text) <= hi:
        add(checks.Finding("LENGTH_OUT_OF_BAND", turn.turn_uid, f"{len(text)}자 (기준 {lo}~{hi})"))


def _check_structure(segment: Segment, outline: dict) -> list[checks.Finding]:
    """화자 교대와 쌍 수. TTS가 화자별로 음성을 붙이므로 교대가 깨지면 방송이 깨진다."""
    out: list[checks.Finding] = []
    expected = ["ANCHOR", "REPORTER"] * len(segment.turns)
    for turn, want in zip(segment.turns, expected):
        if turn.speaker != want:
            out.append(
                checks.Finding("SPEAKER_ORDER", turn.turn_uid, f"{turn.speaker} (기대 {want})")
            )
            break

    want_pairs = len(outline["beats"])
    if segment.qa_pairs != want_pairs:
        out.append(
            checks.Finding(
                "PAIR_COUNT",
                segment.turns[0].turn_uid if segment.turns else segment.segment_id,
                f"{segment.qa_pairs}쌍 (예산 {want_pairs}쌍)",
            )
        )
    return out


# ── 단계 진입점 ───────────────────────────────────────────────────────


def draft(
    facts: FactSet,
    outline: dict,
    provider: LLMProvider,
    *,
    order: int = 1,
    is_lead: bool = False,
    prompt_name: str = "p3_script",
) -> tuple[Segment, ScriptReport]:
    """대본 초안. 팩트카드와 진행 계획만 본다."""
    pairs = len(outline["beats"])
    cards = render_cards(facts)
    prompt = prompts.render(
        prompt_name,
        pairs=pairs,
        article_ref=facts.article_ref,
        cards=cards,
        plan=render_plan(outline),
        opinion_rule=opinion_rule(facts),
        headline_rule=headline_rule(is_lead),
    )
    # 카드 블록을 프리픽스로 둔다. 재작성 때 같은 블록을 다시 보내므로 캐시가 걸린다.
    response = provider.complete(
        LLMRequest(prompt=prompt, cache_prefix=cards, json_mode=True, max_tokens=8192)
    )

    segment, phantom = build_segment(
        parse_object(response.text), facts, outline, order=order, is_lead=is_lead
    )
    segment, fixes = apply_autofix(segment)
    report = verify(segment, facts, outline, phantom=phantom)
    report.findings.extend(fixes)
    report.model = response.model
    report.prompt_digest = prompts.digest(prompt_name)
    return segment, report


def rewrite(
    facts: FactSet,
    outline: dict,
    segment: Segment,
    violations: list[Violation],
    provider: LLMProvider,
    *,
    attempt: int = 2,
    max_attempts: int = 3,
    prompt_name: str = "p3_rewrite",
) -> tuple[Segment, ScriptReport]:
    """J1 또는 코드 검사 FAIL 시 재작성.

    턴 단위로만 다시 만들면 앵커 질문 ↔ 리포터 답변 짝이 깨진다. 꼭지 전체를
    재생성하되 문제 span과 지시를 주입하고, 지적받지 않은 문장은 유지하라고 요구한다.
    """
    cards = render_cards(facts)
    note = ""
    if attempt >= max(1, max_attempts):
        note = (
            "이것이 마지막 시도입니다. 고치지 못할 내용은 **빼십시오.** "
            "다시 걸리면 사람이 손으로 고쳐야 합니다."
        )
    prompt = prompts.render(
        prompt_name,
        pairs=len(outline["beats"]),
        article_ref=facts.article_ref,
        cards=cards,
        previous=render_previous(segment),
        violations=render_violations(violations),
        attempt_note=note,
    )
    response = provider.complete(
        LLMRequest(prompt=prompt, cache_prefix=cards, json_mode=True, max_tokens=8192)
    )

    new_segment, phantom = build_segment(
        parse_object(response.text),
        facts,
        outline,
        order=segment.order,
        is_lead=segment.turns[0].role == "LEAD_Q" if segment.turns else False,
    )
    new_segment, fixes = apply_autofix(new_segment)
    report = verify(new_segment, facts, outline, phantom=phantom, attempt=attempt)
    report.findings.extend(fixes)
    report.model = response.model
    report.prompt_digest = prompts.digest(prompt_name)
    return new_segment, report


def render_violations(violations: list[Violation]) -> str:
    """재작성 프롬프트에 넣을 지적 목록. 어느 턴의 무엇인지와 지시를 함께 준다."""
    lines = [f"  - [{v.turn_uid}] {v.span}\n    → {v.instruction}" for v in violations]
    return "\n".join(lines) or "  (없음)"


def render_previous(segment: Segment) -> str:
    """직전 대본. 유지해야 할 문장을 모델이 글자 그대로 볼 수 있어야 한다."""
    lines = []
    for turn in segment.turns:
        who = "앵커" if turn.speaker == "ANCHOR" else "리포터"
        for text in part_texts(turn):
            lines.append(f"[{turn.turn_uid}] {who}: {text}")
    return "\n".join(lines)
