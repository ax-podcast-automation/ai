"""J1 — 사실성 하드 게이트.

대본의 모든 진술이 팩트카드 집합 안에서 정당화되는가.
"이게 사실인가"를 묻지 않는다. 팩트카드가 닫힌 세계이고,
카드 밖 지식은 존재하지 않는 것으로 취급한다.

  Q1 FABRICATION       카드로 뒷받침되지 않거나 카드와 충돌하는가
  Q2 SCOPE_VIOLATION   어떤 카드로도 원리적으로 근거 지을 수 없는가
  Q3 ATTRIBUTION_ERROR 출처 귀속이 정확한가

Judge는 문항별 판정만 내고, 집계는 코드가 한다 (verdict_for_turn).
"""

from __future__ import annotations

from ..contracts import ArticleVerdict, FactSet, JudgeAnswer, Segment, TurnVerdict


def judge_turn(facts: FactSet, turn_text: str, declared_fact_ids: list[str]) -> list[JudgeAnswer]:
    raise NotImplementedError("J1 문항 호출")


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
    for card in facts.of_type("QUOTE"):
        if card.quote and card.quote in turn_text:
            return answer.model_copy(update={"verdict": "REJECTED"})
    return answer


def judge_article(facts: FactSet, segment: Segment, attempt: int = 1) -> ArticleVerdict:
    raise NotImplementedError("J1")
