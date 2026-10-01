"""J1 — 사실성 하드 게이트.

대본의 모든 진술이 팩트카드 집합 안에서 정당화되는가.
"이게 사실인가"를 묻지 않는다. 팩트카드가 닫힌 세계이고,
카드 밖 지식은 존재하지 않는 것으로 취급한다.

  Q1 FABRICATION       카드로 뒷받침되지 않거나 카드와 충돌하는가
  Q2 SCOPE_VIOLATION   어떤 카드로도 원리적으로 근거 지을 수 없는가
  Q3 ATTRIBUTION_ERROR 출처 귀속이 정확한가

Judge는 문항별 판정만 내고, 집계는 코드가 한다 (verdict_for_turn).
게이트 정책을 바꿀 때 프롬프트를 건드리지 않기 위해서다.

호출 단위 — 턴당 한 번, 문항 셋
-------------------------------
설계 문서 8장의 출력 스키마가 한 응답에 세 답을 담는다. 그래서 턴당 한 번 호출하고
프롬프트가 "각 질문에 독립적으로 답하라"를 요구한다. 문항을 따로 호출하면 교차 오염이
구조적으로 사라지지만 비용이 세 배가 된다. 오염이 실제로 관측되면 그때 가른다 —
지금은 측정할 숫자가 없다.

캐싱 — 비용이 여기서 결정된다
----------------------------
한 기사의 모든 턴이 같은 루브릭과 같은 팩트카드를 본다. 턴이 10개면 그 블록이
10번 계산될 수 있다. 그래서 [루브릭 + 카드]를 프리픽스로 고정하고 턴만 가변부에 둔다.
문항 분해가 호출 수를 늘리는 대가를 여기서 상쇄한다 (설계 문서 13장 비용).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

from .. import prompts
from ..config import GateConfig, RetryConfig
from ..contracts import (
    ArticleVerdict,
    FactSet,
    JudgeAnswer,
    Segment,
    Turn,
    TurnVerdict,
    Violation,
)
from ..providers import LLMProvider, LLMRequest
from ..text.jsonish import parse_object

#: 판정 대상이 아닌 턴. 고정 문구는 코드가 넣었으므로 검증할 것이 없다.
SKIP_ROLES = frozenset({"OPENING", "CLOSING"})

#: `intro_strict: false` 일 때 게이트에서 빼는 역할.
#: 판정 자체는 계속 돌린다 — true 로 바꿨을 때 몇 건 걸릴지 미리 알기 위해서다.
INTRO_ROLES = frozenset({"LEAD_Q", "BRIDGE_Q"})

#: 재작성 지시문 템플릿. LLM이 자유 서술하면 재작성 방향이 흔들린다.
INSTRUCTIONS = {
    "Q1": (
        "팩트카드로 뒷받침되지 않거나 카드와 충돌하는 내용입니다. "
        "카드에 있는 내용으로 바꾸거나 삭제하십시오. 특히 `검토`를 `결정`으로, "
        "`예정`을 `시행`으로 바꾸지 마십시오."
    ),
    "Q2": (
        "어떤 팩트카드로도 근거 지을 수 없는 전망·평가·인과 해석입니다. "
        "삭제하거나 카드가 담은 사실의 범위 안으로 축소하십시오."
    ),
    "MISATTRIBUTED": "출처를 잘못 붙였습니다. 카드의 발화자로 고치십시오.",
    "UNATTRIBUTED": (
        "OPINION 카드의 내용을 귀속 없이 단언했습니다. "
        "`{주체}은 ~라고 {동사}` 형태로 발화자를 붙이십시오."
    ),
    "QUOTE_ALTERED": "인용을 카드 원문 글자 그대로 복사하십시오. 조사·어미를 다듬지 마십시오.",
}


@dataclass
class J1Report:
    """판정 결과와 그 판정이 어떻게 만들어졌는가.

    캘리브레이션에서 쓸 숫자가 전부 여기서 나온다. "이 사람 라벨이 어느 실행,
    어느 프롬프트 버전의 출력에 붙었는가"에 답하지 못하면 측정값을 나중에 못 쓴다.
    """

    article_ref: str
    attempt: int = 1
    verdict: ArticleVerdict | None = None
    #: Judge가 대본에 없는 span을 지어내 기각된 횟수. 오탐의 하한선 지표다.
    rejected_spans: int = 0
    #: 코드가 인용 원문을 찾아 기각한 횟수 (QUOTE_ALTERED 오탐).
    rejected_quotes: int = 0
    #: ABSTAIN 때문에 다시 호출한 턴.
    resampled_turns: list[str] = field(default_factory=list)
    #: 게이트에서 빠진 턴과 그 이유. intro_strict: false 일 때 쌓인다.
    report_tier_turns: list[str] = field(default_factory=list)
    #: 게이트에서 빠졌지만 위반 판정을 받은 턴. intro_strict 를 켰을 때 걸릴 건수다.
    would_fail_if_strict: list[str] = field(default_factory=list)
    model: str | None = None
    prompt_digest: str | None = None
    input_tokens: int = 0
    cached_tokens: int = 0
    output_tokens: int = 0

    def passed(self) -> bool:
        """게이트 판정. tier를 적용한 결과다.

        `ArticleVerdict.passed()` 는 모든 턴을 critical로 보는 엄격한 읽기이고,
        여기서는 report tier를 제외한다. `intro_strict: true` 면 둘이 같아진다.
        """
        if not self.verdict:
            return True
        gated = [t for t in self.verdict.turns if t.turn_uid not in self.report_tier_turns]
        return not any(t.failed() for t in gated)

    def summary(self) -> str:
        if not self.verdict:
            return "판정 없음"
        failed = [t.turn_uid for t in self.verdict.turns if t.failed()]
        bits = [f"{len(self.verdict.turns)}턴 판정"]
        bits.append("PASS" if self.passed() else f"FAIL ({', '.join(failed)})")
        if self.rejected_spans:
            bits.append(f"span 기각 {self.rejected_spans}건")
        if self.rejected_quotes:
            bits.append(f"인용 기각 {self.rejected_quotes}건")
        if self.would_fail_if_strict:
            bits.append(f"strict면 추가 FAIL {len(self.would_fail_if_strict)}턴")
        return " · ".join(bits)


# ── 렌더링 ────────────────────────────────────────────────────────────


def render_cards(facts: FactSet) -> str:
    """판정 기준이 되는 닫힌 세계. 인용은 대조 대상이므로 원문을 그대로 보여준다."""
    lines = []
    for card in facts.cards:
        head = f"{card.fact_id} [{card.type}]"
        if card.speaker:
            head += f" {card.speaker}"
        body = [f"{head}\n  {card.text}"]
        if card.quote:
            body.append(f"  인용 원문: {card.quote}")
        if card.absolute_dates:
            body.append("  날짜: " + ", ".join(d.isoformat() for d in card.absolute_dates))
        lines.append("\n".join(body))
    return "【 팩트카드 】\n\n" + "\n\n".join(lines)


def cache_prefix(facts: FactSet) -> str:
    """루브릭 + 카드. 한 기사의 턴 전부가 이 블록을 공유한다.

    순서를 섞으면 캐시가 조용히 깨진다. 조립을 호출부에 맡기지 않는다.
    """
    return prompts.load("j1_rubric") + "\n\n" + render_cards(facts)


def judged_text(turn: Turn) -> str:
    """J1이 보는 문자열.

    BRIDGE_Q 는 part마다 생성 주체가 다르다. P4b가 만든 recap/bridge 는 J2 소관이므로
    여기서는 P3가 만든 part만 본다 (architecture.md 3장). P3 직후에는 아직
    recap/bridge 가 없지만, 사람이 고친 대본을 재검증할 때를 위해 걸러둔다.
    """
    if turn.parts:
        return " ".join(
            p.text
            for p in (turn.parts.headline, turn.parts.question)
            if p and p.text and p.origin == "P3"
        ).strip()
    return turn.text.strip()


def declared_ids(turn: Turn) -> list[str]:
    """이 턴이 근거로 선언한 카드. 인트로는 headline part가 들고 있다."""
    ids = list(turn.fact_ids) + list(turn.premise_fact_ids)
    if turn.parts and turn.parts.headline:
        ids += turn.parts.headline.fact_ids
    out: list[str] = []
    for fid in ids:
        if fid not in out:
            out.append(fid)
    return out


def targets(segment: Segment) -> list[Turn]:
    """판정할 턴. 고정 문구와 이미 검증된 텍스트는 건너뛴다."""
    return [
        t
        for t in segment.turns
        if t.role not in SKIP_ROLES and t.verified_by is None and judged_text(t)
    ]


# ── 호출 ──────────────────────────────────────────────────────────────


def judge_turn(
    facts: FactSet,
    turn_text: str,
    declared_fact_ids: list[str],
    provider: LLMProvider,
    *,
    turn_uid: str = "",
    speaker: str = "REPORTER",
    role: str = "ANSWER",
    prefix: str | None = None,
) -> tuple[list[JudgeAnswer], object]:
    """문항 셋을 한 번에 묻는다. 돌려주는 것은 판정과 응답 메타데이터다."""
    prompt = prompts.render(
        "j1_turn",
        turn_uid=turn_uid,
        speaker=speaker,
        role=role,
        turn_text=turn_text,
        declared_fact_ids=", ".join(declared_fact_ids) or "(없음)",
    )
    response = provider.complete(
        LLMRequest(
            system=prompts.load("j1_system"),
            prompt=prompt,
            cache_prefix=prefix if prefix is not None else cache_prefix(facts),
            json_mode=True,
            max_tokens=4096,
        )
    )
    return parse_answers(parse_object(response.text)), response


def parse_answers(payload: dict) -> list[JudgeAnswer]:
    """응답을 계약으로. 형식이 깨진 답은 ABSTAIN으로 떨어뜨린다.

    버리지 않는 것이 중요하다 — 문항이 사라지면 그 문항은 판정받지 않은 것이 되고,
    집계는 그것을 통과로 읽는다. 보수적 판정 원칙(3장 원칙 3)에 따라 ABSTAIN이다.
    """
    raw = payload.get("answers")
    found: dict[str, JudgeAnswer] = {}
    for item in raw if isinstance(raw, list) else []:
        if not isinstance(item, dict):
            continue
        qid = str(item.get("question_id", "")).upper()
        if qid not in ("Q1", "Q2", "Q3") or qid in found:
            continue
        try:
            found[qid] = JudgeAnswer(
                question_id=qid,  # type: ignore[arg-type]
                verdict=str(item.get("verdict", "ABSTAIN")).upper(),  # type: ignore[arg-type]
                explanation=str(item.get("explanation", "")).strip(),
                span=_clean(item.get("span")),
                subtype=item.get("subtype") if qid == "Q3" else None,
                grounding_fact_ids=[
                    f for f in item.get("grounding_fact_ids") or [] if isinstance(f, str)
                ],
                expected_source=_clean(item.get("expected_source")),
                expected_quote=_clean(item.get("expected_quote")),
            )
        except Exception as e:  # 계약 위반. 통과로 읽히지 않게 ABSTAIN으로 둔다.
            found[qid] = JudgeAnswer(
                question_id=qid,  # type: ignore[arg-type]
                verdict="ABSTAIN",
                explanation=f"판정 형식이 올바르지 않습니다: {e}",
            )

    for qid in ("Q1", "Q2", "Q3"):
        if qid not in found:
            found[qid] = JudgeAnswer(
                question_id=qid,  # type: ignore[arg-type]
                verdict="ABSTAIN",
                explanation="판정이 누락되었습니다.",
            )
    return [found["Q1"], found["Q2"], found["Q3"]]


def _clean(value: object) -> str | None:
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None


# ── 후처리 ────────────────────────────────────────────────────────────


def verify_span(answer: JudgeAnswer, turn_text: str) -> JudgeAnswer:
    """오탐 자동 기각 — Judge가 대본에 없는 span을 지어냈으면 REJECTED.

    의미 타당성을 보장하지는 않는다. 기각되지 않은 span도 로깅한다.
    통짜 판정 구조에서는 검증할 대상 자체가 없다. 문항 분해 + span 요구가
    만들어낸 이득이다.
    """
    if answer.verdict == "VIOLATION" and answer.span and answer.span not in turn_text:
        return answer.model_copy(update={"verdict": "REJECTED"})
    return answer


def verify_quote(answer: JudgeAnswer, facts: FactSet, turn_text: str) -> JudgeAnswer:
    """QUOTE_ALTERED는 코드가 확정한다.

    인용은 표현 변형이 금지되어 있어 숫자와 달리 문자열 대조가 작동한다.
    같은 '코드 대조'인데 숫자는 안 되고 인용은 되는 이유는
    표현 자유도를 생성 단계에서 막았느냐 아니냐에 있다.
    """
    if answer.subtype != "QUOTE_ALTERED":
        return answer
    for card in facts.quotable():
        if card.quote in turn_text:
            return answer.model_copy(update={"verdict": "REJECTED"})
    return answer


def postprocess(
    answers: list[JudgeAnswer], facts: FactSet, turn_text: str
) -> tuple[list[JudgeAnswer], int, int]:
    """(판정, span 기각 수, 인용 기각 수)."""
    out: list[JudgeAnswer] = []
    spans = quotes = 0
    for answer in answers:
        checked = verify_span(answer, turn_text)
        if checked.verdict == "REJECTED" and answer.verdict == "VIOLATION":
            spans += 1
            out.append(checked)
            continue
        requoted = verify_quote(checked, facts, turn_text)
        if requoted.verdict == "REJECTED" and checked.verdict == "VIOLATION":
            quotes += 1
        out.append(requoted)
    return out, spans, quotes


def majority(samples: list[list[JudgeAnswer]]) -> list[JudgeAnswer]:
    """문항별 다수결. 동수면 보수적으로 가장 무거운 판정을 택한다.

    애매하면 FAIL 쪽으로 기운다 — 미탐의 비용이 오탐의 비용보다 크다(원칙 3).
    """
    severity = {"VIOLATION": 3, "ABSTAIN": 2, "REJECTED": 1, "PASS": 0}
    out: list[JudgeAnswer] = []
    for i, qid in enumerate(("Q1", "Q2", "Q3")):
        candidates = [s[i] for s in samples if i < len(s) and s[i].question_id == qid]
        if not candidates:
            continue
        counts = Counter(c.verdict for c in candidates)
        top = max(counts.values())
        winners = [v for v, n in counts.items() if n == top]
        chosen = max(winners, key=lambda v: severity.get(v, 0))
        out.append(next(c for c in candidates if c.verdict == chosen))
    return out


def verdict_for_turn(
    turn_uid: str, answers: list[JudgeAnswer], *, attempt: int = 1, rejected_spans: int = 0
) -> TurnVerdict:
    """턴 판정. 집계는 코드가 한다 (원칙 1)."""
    return TurnVerdict(
        turn_uid=turn_uid, attempt=attempt, answers=answers, rejected_spans=rejected_spans
    )


# ── 기사 단위 ─────────────────────────────────────────────────────────


def judge_article(
    facts: FactSet,
    segment: Segment,
    provider: LLMProvider,
    *,
    gates: GateConfig | None = None,
    retry: RetryConfig | None = None,
    attempt: int = 1,
) -> tuple[ArticleVerdict, J1Report]:
    """꼭지 하나를 턴별로 판정한다.

    기사 단위 하드 게이트다. 한 턴이라도 FAIL이면 꼭지 전체를 P3가 다시 쓴다 —
    턴만 고치면 앵커 질문과 리포터 답변의 짝이 깨진다.
    """
    gates = gates or GateConfig()
    retry = retry or RetryConfig()
    report = J1Report(article_ref=segment.article_ref, attempt=attempt)
    prefix = cache_prefix(facts)
    verdicts: list[TurnVerdict] = []

    for turn in targets(segment):
        text = judged_text(turn)
        answers, response = judge_turn(
            facts,
            text,
            declared_ids(turn),
            provider,
            turn_uid=turn.turn_uid,
            speaker=turn.speaker,
            role=turn.role,
            prefix=prefix,
        )
        _tally(report, response)
        answers, spans, quotes = postprocess(answers, facts, text)

        # ABSTAIN 재샘플. 애매한 것을 강제로 찍게 만들면 그게 노이즈의 주 원인이 된다.
        if any(a.verdict == "ABSTAIN" for a in answers) and retry.abstain_resample > 1:
            samples = [answers]
            for _ in range(retry.abstain_resample - 1):
                extra, extra_response = judge_turn(
                    facts,
                    text,
                    declared_ids(turn),
                    provider,
                    turn_uid=turn.turn_uid,
                    speaker=turn.speaker,
                    role=turn.role,
                    prefix=prefix,
                )
                _tally(report, extra_response)
                processed, s, q = postprocess(extra, facts, text)
                spans += s
                quotes += q
                samples.append(processed)
            answers = majority(samples)
            report.resampled_turns.append(turn.turn_uid)

        report.rejected_spans += spans
        report.rejected_quotes += quotes
        verdict = verdict_for_turn(
            turn.turn_uid, answers, attempt=attempt, rejected_spans=spans
        )
        verdicts.append(verdict)

        # tier. 판정은 돌리고 게이트에서만 뺀다.
        if turn.role in INTRO_ROLES and not gates.intro_strict:
            report.report_tier_turns.append(turn.turn_uid)
            if verdict.failed():
                report.would_fail_if_strict.append(turn.turn_uid)

        if response is not None:
            report.model = getattr(response, "model", None) or report.model

    article = ArticleVerdict(article_ref=segment.article_ref, attempt=attempt, turns=verdicts)
    report.verdict = article
    report.prompt_digest = prompts.digest("j1_rubric")
    return article, report


def _tally(report: J1Report, response: object) -> None:
    """토큰 집계. 캐시가 실제로 걸렸는지를 여기서 확인한다."""
    report.input_tokens += getattr(response, "input_tokens", None) or 0
    report.output_tokens += getattr(response, "output_tokens", None) or 0
    report.cached_tokens += getattr(response, "cached_tokens", None) or 0


def violations_from(verdict: ArticleVerdict, *, skip: list[str] | None = None) -> list[Violation]:
    """재작성 지시. instruction은 코드가 템플릿으로 만든다.

    LLM이 자유 서술하면 재작성 방향이 흔들린다. 그리고 게이트 정책을 바꿀 때
    프롬프트를 건드리지 않아도 된다.
    """
    skip = skip or []
    out: list[Violation] = []
    for turn in verdict.turns:
        if turn.turn_uid in skip:
            continue
        for answer in turn.answers:
            if answer.verdict != "VIOLATION" or not answer.span:
                continue
            key = answer.question_id
            if answer.question_id == "Q3" and answer.subtype:
                key = answer.subtype
            out.append(
                Violation(
                    turn_uid=turn.turn_uid,
                    question_id=answer.question_id,
                    span=answer.span,
                    instruction=INSTRUCTIONS.get(key, answer.explanation),
                    subtype=answer.subtype,
                    expected_source=answer.expected_source,
                )
            )
    return out


def mark_verified(segment: Segment, report: J1Report) -> Segment:
    """통과한 턴에 `verified_by="J1"` 을 박는다.

    이게 없으면 J2가 P3 문장까지 판정해서 같은 문장에 다른 판정이 붙는다
    (캘리브레이션 오염). J2의 검사 범위가 `verified_by is None` 이라는 것이
    architecture.md 3장 표의 전부다.
    """
    failed = {t.turn_uid for t in (report.verdict.turns if report.verdict else []) if t.failed()}
    judged = {t.turn_uid for t in targets(segment)}

    turns = []
    for turn in segment.turns:
        if turn.turn_uid not in judged or turn.turn_uid in failed:
            turns.append(turn)
            continue
        parts = turn.parts
        if parts:
            update = {}
            for name in ("headline", "question"):
                part = getattr(parts, name)
                if part and part.origin == "P3":
                    update[name] = part.model_copy(update={"verified_by": "J1"})
            parts = parts.model_copy(update=update)
        turns.append(turn.model_copy(update={"verified_by": "J1", "parts": parts}))
    return segment.model_copy(update={"turns": turns})
