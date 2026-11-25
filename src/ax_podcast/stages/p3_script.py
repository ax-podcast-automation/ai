"""P3 — 낭독 원고. 아나운서 1인, 기사 한 건 = 문단 1~3개.

팩트카드만 보고 쓴다. 원문 기사를 주지 않는다 — 주면 세상 지식으로 카드 밖 내용을
채우고, 그 경로는 검증되지 않는다.

숫자는 문자 표기로 쓴다 (`4조3363억원`). 한글 읽기 변환은 P5 전용.

검사를 두 층으로 나눈다
----------------------
    하드   사실성·읽기에 걸린 것. 폴백 사다리(L1 → L2 → L3)로 간다
           없는 카드·문단 참조 · 한자 · 큰따옴표 · 금지 상대날짜 · 인용 불일치
           · 귀속 누락 · 이름 소개 누락 · 방송 주체 혼동 · 빈 문단

    리포트 쌓아서 보고 프롬프트를 고친다 — 문단 길이 · 문단 수 · 자동 수정 적용

길이를 하드로 걸면 팩트가 적은 꼭지에서 채우려는 압력이 생기는데, 그게 바로 이
파이프라인이 피하려는 실패 모드다. "길이는 목표가 아니라 결과값".

고치는 방법이 하나뿐인 것(따옴표, `이날 `)은 검사 **전에** `text/autofix.py` 가 고친다.

2인 대담판(질문–답변 쌍, 화자 교대, 질문 유형 반복)은 태그 `dialogue-v1` 에 있다.
설계: docs/pipeline/monologue_and_coverage.md §2-4, §3-4.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date

from .. import prompts
from ..contracts import FactSet, Segment, Turn, Violation
from ..providers import LLMProvider, LLMRequest
from ..text import checks
from ..text.autofix import autofix
from ..text.dates import FORBIDDEN_RELATIVE, broadcast_form, find_forbidden_relative
from ..text.jsonish import parse_object

#: 문단 길이 밴드(공백 포함). VOU 수기 데모 6문단이 169~239자였다. 리포트 기준이다.
PARAGRAPH_BAND = (120, 260)

#: 방송 주체 혼동. 기사를 쓴 신문과 방송하는 곳은 다른 조직이다.
OUTLET_SELF = re.compile(r"우리신문|본지|저희 신문")

#: 하드 게이트 대상 코드. 나머지는 리포트다.
HARD_CODES = frozenset(
    {
        "PHANTOM_FACT_ID",
        "PHANTOM_PARAGRAPH",
        "CHARSET_HANJA",
        "QUOTE_STYLE",
        "FORBIDDEN_RELATIVE_DATE",
        "QUOTE_NOT_COPIED",
        "UNATTRIBUTED_OPINION",
        "NAME_NOT_INTRODUCED",
        "OUTLET_SELF_REFERENCE",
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
        """재작성(L1)으로 넘길 지시. 하드만 넘긴다."""
        return [
            Violation(
                turn_uid=f.turn_uid,
                question_id="Q1",
                span=(f.span or f.detail)[:200],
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
    "PHANTOM_PARAGRAPH": "계획에 없는 문단입니다.",
    "CHARSET_HANJA": "한자를 한글로 바꾸십시오. TTS가 읽지 못합니다.",
    "QUOTE_STYLE": "큰따옴표를 작은따옴표로 바꾸십시오.",
    "FORBIDDEN_RELATIVE_DATE": (
        "`어제`·`전날`·`현재 N일` 같은 상대 표현을 쓰지 말고 카드의 날짜를 그대로 쓰십시오."
    ),
    "QUOTE_NOT_COPIED": "인용문을 카드의 글자 그대로 복사하십시오. 조사·어미를 다듬지 마십시오.",
    "UNATTRIBUTED_OPINION": "의견을 쓸 때는 카드의 발화자를 붙이십시오.",
    "NAME_NOT_INTRODUCED": "인물을 처음 언급할 때 소속·이름·직함을 모두 쓰십시오.",
    "OUTLET_SELF_REFERENCE": (
        "방송하는 곳과 기사를 쓴 신문은 다른 조직입니다. 카드의 발화자를 쓰십시오."
    ),
    "EMPTY_TEXT": "빈 문단이 있습니다. 카드의 내용으로 채우십시오.",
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
        # ISO 날짜(`2026-11-04`)는 보여주지 않는다. 날짜는 카드 문장 안에 방송일 기준
        # 표현으로 들어 있다 — 따로 보여주면 모델이 `2026년 11월 4일` 을 다시 쓴다.
        lines.append("\n".join(body))
    return "\n\n".join(lines)


def opinion_rule(facts: FactSet) -> str:
    """의견 카드 유무를 프롬프트에 명시한다.

    "의견이 없으면 평가하지 마라"를 추상적으로 적으면 모델이 판단해야 한다.
    유무를 코드가 알려주면 판단할 일이 없어진다.
    """
    opinions = facts.of_type("OPINION")
    if not opinions:
        return (
            "이 기사에는 의견 카드가 **없습니다.** 반응·평가·우려·전망을 쓰지 마십시오. "
            "사실만 전합니다."
        )
    speakers = sorted({c.speaker for c in opinions if c.speaker})
    return f"이 기사의 의견 카드 발화자: {', '.join(speakers)} — 의견은 반드시 발화자를 붙입니다"


def render_plan(outline: dict) -> str:
    """진행 계획. 문단마다 id 와 전할 카드. 첫 문단이 리드다."""
    lines = []
    for i, item in enumerate(outline["paragraphs"]):
        head = f"{item['paragraph_id']}" + (" (리드)" if i == 0 else "")
        lines.append(head)
        lines.append("  전할 카드: " + ", ".join(item["fact_ids"]))
        if item.get("focus"):
            lines.append(f"  초점: {item['focus']}")
    return "\n".join(lines)


# ── 응답 → 문단 ───────────────────────────────────────────────────────


def _text_of(raw: object) -> str:
    if isinstance(raw, dict):
        value = raw.get("text")
        return value.strip() if isinstance(value, str) else ""
    return ""


def _fact_ids(raw: object, known: set[str], phantom: list[str]) -> list[str]:
    out: list[str] = []
    values = raw.get("fact_ids") if isinstance(raw, dict) else None
    for fid in values if isinstance(values, list) else []:
        if not isinstance(fid, str):
            continue
        if fid in known:
            if fid not in out:
                out.append(fid)
        elif fid and fid not in phantom:
            phantom.append(fid)
    return out


def paragraphs_by_id(payload: dict) -> dict[str, dict]:
    """응답의 문단을 **id 로** 모은다. 위치로 맞추지 않는다.

    대담판 재작성이 위치로 맞추다 고친 질문을 버렸다 — 실측 r_20261030T0124_a01e 에서
    재작성 6회가 전부 그랬다 (설계안 §1 ②). id 가 없거나 같은 id 가 두 번 오면
    처음 것만 쓴다.
    """
    raw = payload.get("paragraphs") if isinstance(payload, dict) else None
    out: dict[str, dict] = {}
    for item in raw if isinstance(raw, list) else []:
        if isinstance(item, dict) and isinstance(item.get("id"), str):
            out.setdefault(item["id"].strip(), item)
    return out


def build_segment(
    payload: dict,
    facts: FactSet,
    outline: dict,
    *,
    order: int,
) -> tuple[Segment, list[str], list[str]]:
    """모델 응답을 Segment로. 계획의 문단 id 순서를 따른다.

    리드(첫 문단)가 없거나 비면 빈 문단으로 둔다 — EMPTY_TEXT 로 걸린다. 리드가 아닌
    문단이 없거나 비면 **덜어낸다**: 프롬프트가 맥락 없이 떠 있는 카드는 빼라고 한다
    (`PARAGRAPH_OMITTED`, 리포트). 계획에 없는 id 는 따로 모은다.

    Returns:
        (꼭지, 없는 카드 id, 계획에 없는 문단 id)
    """
    known = {c.fact_id for c in facts.cards}
    phantom: list[str] = []
    planned = [item["paragraph_id"] for item in outline["paragraphs"]]
    given = paragraphs_by_id(payload)

    turns = []
    for index, pid in enumerate(planned):
        raw = given.get(pid, {})
        if index > 0 and not _text_of(raw):
            continue  # 덜어낸 문단 — verify 가 PARAGRAPH_OMITTED 로 남긴다
        turns.append(
            Turn(
                turn_uid=pid,
                article_ref=facts.article_ref,
                role="NEWS",
                origin="P3",
                text=_text_of(raw),
                fact_ids=_fact_ids(raw, known, phantom),
            )
        )
    stray = [pid for pid in given if pid not in planned]
    segment = Segment(
        segment_id=f"S{order:02d}",
        article_ref=facts.article_ref,
        order=order,
        topic_label=outline.get("topic_label", ""),
        topic_label_origin=outline.get("topic_label_origin", "llm_shortened"),
        turns=turns,
    )
    return segment, phantom, stray


def draft(
    facts: FactSet,
    outline: dict,
    provider: LLMProvider,
    *,
    order: int = 1,
    broadcast: date | None = None,
    prompt_name: str = "p3_mono",
) -> tuple[Segment, ScriptReport]:
    """낭독 원고 초안(L0). 팩트카드와 진행 계획만 본다."""
    cards = render_cards(facts)
    planned = len(outline["paragraphs"])
    prompt = prompts.render(
        prompt_name,
        paragraphs=planned,
        article_ref=facts.article_ref,
        cards=cards,
        plan=render_plan(outline),
        opinion_rule=opinion_rule(facts),
    )
    # 카드 블록을 프리픽스로 둔다. 문단 재작성 때 같은 블록을 다시 보내므로 캐시가 걸린다.
    response = provider.complete(
        LLMRequest(prompt=prompt, cache_prefix=cards, json_mode=True, max_tokens=8192)
    )
    segment, phantom, stray = build_segment(
        parse_object(response.text), facts, outline, order=order
    )
    segment, fixes = apply_autofix(segment, broadcast=broadcast)
    report = verify(segment, facts, phantom=phantom, phantom_paragraphs=stray, planned=planned)
    report.findings.extend(fixes)
    report.model = response.model
    report.prompt_digest = prompts.digest(prompt_name)
    return segment, report


# ── 문단 재작성 (L1) ──────────────────────────────────────────────────


def render_fix_blocks(segment: Segment, outline: dict, violations: list[Violation]) -> str:
    """고칠 문단 + 그 문단의 카드 + 지적, 그리고 앞뒤 문단(읽기 전용).

    앞뒤 문단을 주는 이유는 같은 말을 반복하지 않게 하려는 것뿐이다. 그 문단들은
    출력해도 코드가 버린다 (`fix_paragraphs`).
    """
    planned = {item["paragraph_id"]: item["fact_ids"] for item in outline["paragraphs"]}
    flagged = {v.turn_uid for v in violations}
    paragraphs = segment.paragraphs
    shown: set[int] = set()
    for i, turn in enumerate(paragraphs):
        if turn.turn_uid in flagged:
            shown.update({i - 1, i, i + 1})

    lines: list[str] = []
    for i, turn in enumerate(paragraphs):
        if i not in shown:
            continue
        uid = turn.turn_uid
        if uid in flagged:
            cards = ", ".join(planned.get(uid) or turn.fact_ids) or "(없음)"
            lines.append(f"[고칠 문단 {uid}] 카드: {cards}")
            lines.append(f"  현재: {turn.text}")
            lines.append("  지적:")
            for v in violations:
                if v.turn_uid == uid:
                    lines.append(f"    - {v.span}\n      → {v.instruction}")
        else:
            lines.append(f"[읽기만 할 문단 {uid}]")
            lines.append(f"  {turn.text}")
        lines.append("")
    return "\n".join(lines).rstrip()


def fix_paragraphs(
    facts: FactSet,
    outline: dict,
    segment: Segment,
    violations: list[Violation],
    provider: LLMProvider,
    *,
    attempt: int = 2,
    last: bool = False,
    broadcast: date | None = None,
    prompt_name: str = "p3_mono_fix",
) -> tuple[Segment, ScriptReport]:
    """L1 — 지적된 문단만 다시 쓴다. 나머지 문단은 **원래 Turn 객체 그대로** 둔다.

    대담판은 꼭지 전체를 다시 생성하고 위치로 맞추다가 고친 문장을 버렸다
    (설계안 §1 ②). 여기서는 지적된 id 의 응답만 받아들이고, 나머지는 코드가 되돌려
    끼운다 — 이미 J1 을 통과한 문단은 `verified_by` 가 남아 다시 판정되지 않는다.
    응답에 지적된 id 가 없으면 그 문단은 고쳐지지 않은 채로 남는다.
    """
    flagged = [p.turn_uid for p in segment.paragraphs if p.turn_uid in {v.turn_uid for v in violations}]
    cards = render_cards(facts)
    note = (
        "이것이 마지막 시도입니다. 고치지 못할 내용은 **빼십시오.** 다시 걸리면 이 문장은 "
        "원고에서 삭제됩니다."
        if last
        else ""
    )
    prompt = prompts.render(
        prompt_name,
        article_ref=facts.article_ref,
        cards=cards,
        blocks=render_fix_blocks(segment, outline, violations),
        attempt_note=note,
    )
    response = provider.complete(
        LLMRequest(prompt=prompt, cache_prefix=cards, json_mode=True, max_tokens=8192)
    )
    given = paragraphs_by_id(parse_object(response.text))

    known = {c.fact_id for c in facts.cards}
    phantom: list[str] = []
    lead = segment.paragraphs[0].turn_uid if segment.paragraphs else None
    turns = []
    for turn in segment.turns:
        raw = given.get(turn.turn_uid)
        if turn.turn_uid not in flagged or raw is None:
            turns.append(turn)
            continue
        if turn.turn_uid != lead and not _text_of(raw):
            continue  # "빼는 것이 첫 번째 방법" — 리드가 아니면 문단째 덜어낸다
        turns.append(
            turn.model_copy(
                update={
                    "text": _text_of(raw),
                    "fact_ids": _fact_ids(raw, known, phantom),
                    "origin": "P3",
                    "verified_by": None,
                }
            )
        )
    fixed = segment.model_copy(update={"turns": turns})
    fixed, fixes = apply_autofix(fixed, broadcast=broadcast)
    report = verify(
        fixed, facts, phantom=phantom, planned=len(outline["paragraphs"]), attempt=attempt
    )
    report.findings.extend(fixes)
    report.model = response.model
    report.prompt_digest = prompts.digest(prompt_name)
    return fixed, report


# ── 자동 수정 ──────────────────────────────────────────────────────────


def apply_autofix(
    segment: Segment, *, broadcast: date | None = None
) -> tuple[Segment, list[checks.Finding]]:
    """고치는 방법이 하나뿐인 것은 코드가 고친다 — 따옴표, `이날 `.

    검사·J1 **앞에서** 적용한다. J1은 고친 텍스트를 판정하므로 통과 사실이 그대로
    유효하다. 적용 사실은 리포트 항목(soft)으로 남긴다 — 무엇을 고쳤는지는 보여야 한다.
    이미 검증된 문단(`verified_by` 있음)은 건드리지 않는다 — 고치면 판정이 무효가 된다.
    """
    findings: list[checks.Finding] = []
    turns = []
    for turn in segment.turns:
        if turn.verified_by is not None:
            turns.append(turn)
            continue
        fixed, applied = autofix(turn.text)
        if broadcast is not None and (dated := broadcast_form(fixed, broadcast)) != fixed:
            fixed, applied = dated, [*applied, "AUTOFIX_BROADCAST_DATE"]
        findings.extend(checks.Finding(code, turn.turn_uid, turn.text[:60]) for code in applied)
        turns.append(turn.model_copy(update={"text": fixed}) if applied else turn)
    return segment.model_copy(update={"turns": turns}), findings


# ── 검사 ──────────────────────────────────────────────────────────────


def verify(
    segment: Segment,
    facts: FactSet,
    *,
    phantom: list[str] | None = None,
    phantom_paragraphs: list[str] | None = None,
    planned: int | None = None,
    attempt: int = 1,
) -> ScriptReport:
    """결정론 검사. 정답이 코드로 알려진 것을 Judge에게 묻지 않는다.

    Args:
        phantom: 응답이 근거로 단 없는 카드 id.
        phantom_paragraphs: 계획에 없는 문단 id.
        planned: 계획한 문단 수. 다르면 리포트.
    """
    report = ScriptReport(article_ref=segment.article_ref, attempt=attempt)
    add = report.findings.append
    paragraphs = segment.paragraphs
    first = paragraphs[0].turn_uid if paragraphs else segment.segment_id

    for fid in phantom or []:
        add(checks.Finding("PHANTOM_FACT_ID", first, f"없는 카드: {fid}"))
    for pid in phantom_paragraphs or []:
        add(checks.Finding("PHANTOM_PARAGRAPH", first, f"계획에 없는 문단: {pid}"))

    # 닫힌 세계 전체를 비교 대상으로 둔다 — 인용 원문과 카드 본문 모두.
    quotable = [c.quote for c in facts.quotable() if c.quote] + [c.text for c in facts.cards]

    for turn in paragraphs:
        text = turn.text.strip()
        if not text:
            add(checks.Finding("EMPTY_TEXT", turn.turn_uid, "문단 본문이 비었습니다"))
            continue
        report.findings.extend(checks.check_charset(turn.turn_uid, text))
        report.findings.extend(checks.check_quote_style(turn.turn_uid, text))
        if hits := find_forbidden_relative(text):
            add(
                checks.Finding(
                    "FORBIDDEN_RELATIVE_DATE",
                    turn.turn_uid,
                    f"금지 상대 표현: {', '.join(sorted(set(hits)))}",
                    span=_first_match(FORBIDDEN_RELATIVE, text, hits),
                )
            )
        if m := OUTLET_SELF.search(text):
            add(
                checks.Finding(
                    "OUTLET_SELF_REFERENCE", turn.turn_uid, "방송 주체 혼동", span=m.group(0)
                )
            )
        _check_attribution(turn, facts, text, add)
        _check_quotes(turn, quotable, text, add)
        _check_length(turn, text, add)

    named = [(t.turn_uid, t.text) for t in paragraphs]
    report.findings.extend(checks.check_name_introduction(named))

    if planned is not None and len(paragraphs) != planned:
        code = "PARAGRAPH_OMITTED" if len(paragraphs) < planned else "PARAGRAPH_COUNT"
        add(checks.Finding(code, first, f"{len(paragraphs)}문단 (계획 {planned}문단)"))
    return report


def _first_match(pattern: re.Pattern[str], text: str, hits: list[str]) -> str:
    """인용 밖에서 걸린 첫 표현. span 은 텍스트에 그대로 있어야 L2 가 문장을 찾는다."""
    for hit in hits:
        if hit in text:
            return hit
    m = pattern.search(text)
    return m.group(0) if m else hits[0]


def _check_attribution(turn: Turn, facts: FactSet, text: str, add) -> None:
    """의견을 썼으면 발화 주체가 문장에 있어야 한다.

    주체 없는 평가문은 방송사 판단이 된다. 이름 두 글자가 본문에 있는지만 본다 —
    문장 구조 판단은 J1 Q3 소관이고, 여기서는 아예 없는 경우만 잡는다.
    문장으로 짚을 수 없어 span 이 없다 — L2 대상이 아니다.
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
    return bool(len(title) >= 2 and re.search(rf"{re.escape(surname)}\s*{re.escape(title)}", text))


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

    비교 대상을 카드의 `quote` 필드로 한정하면 **오탐이 난다** — 한국어 기사는
    작은따옴표를 직접 인용뿐 아니라 제목·강조에도 쓴다. 그래서 묻는 것을
    **"카드 어딘가에 그 글자가 있는가"** 로 바꿨다. 지어낸 인용은 여전히 걸리고,
    카드에서 베낀 이름은 통과한다.
    """
    for fragment in quoted_spans(text):
        if any(fragment in source for source in allowed):
            continue
        add(
            checks.Finding(
                "QUOTE_NOT_COPIED",
                turn.turn_uid,
                f"카드에 없는 인용입니다: '{fragment[:40]}'",
                span=fragment,
            )
        )


def _check_length(turn: Turn, text: str, add) -> None:
    """밴드 밖이면 리포트. 게이트가 아니다."""
    lo, hi = PARAGRAPH_BAND
    if not lo <= len(text) <= hi:
        add(checks.Finding("LENGTH_OUT_OF_BAND", turn.turn_uid, f"{len(text)}자 (기준 {lo}~{hi})"))
