"""J1 / J2 — 판정 결과.

Judge는 문항별 판정만 내고, 통과/불통과 집계는 코드가 한다.
게이트 정책을 바꿀 때 프롬프트를 건드리지 않기 위해서다.
j1_factuality.md 3장 원칙 1 참고.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, model_validator

from .common import Verdict

QuestionId = Literal["Q1", "Q2", "Q3"]
AttributionSubtype = Literal["MISATTRIBUTED", "UNATTRIBUTED", "QUOTE_ALTERED"]


class JudgeAnswer(BaseModel):
    question_id: QuestionId
    verdict: Verdict
    explanation: str

    span: str | None = Field(
        default=None,
        description="VIOLATION 필수. 대본에서 그대로 복사한 문자열. "
        "요약하거나 바꿔 쓰면 후처리가 REJECTED로 기각한다",
    )
    subtype: AttributionSubtype | None = None
    grounding_fact_ids: list[str] = Field(default_factory=list)
    expected_source: str | None = None
    expected_quote: str | None = None

    @model_validator(mode="after")
    def _check(self) -> JudgeAnswer:
        if self.verdict == "VIOLATION" and not self.span:
            raise ValueError(f"{self.question_id}: VIOLATION은 span이 필수")
        if self.subtype and self.question_id != "Q3":
            raise ValueError("subtype은 Q3 전용")
        return self


class TurnVerdict(BaseModel):
    """턴 하나에 대한 세 문항의 판정 + 코드 후처리 결과."""

    turn_uid: str
    attempt: int = 1
    answers: list[JudgeAnswer] = Field(default_factory=list)
    rejected_spans: int = Field(
        default=0, description="Judge가 대본에 없는 span을 지어낸 횟수"
    )

    def failed(self) -> bool:
        """critical VIOLATION이 하나라도 살아남거나 ABSTAIN이 남으면 FAIL."""
        for a in self.answers:
            if a.verdict == "VIOLATION":
                return True
            if a.verdict == "ABSTAIN":
                return True
        return False


class ArticleVerdict(BaseModel):
    article_ref: str
    attempt: int
    turns: list[TurnVerdict] = Field(default_factory=list)

    def passed(self) -> bool:
        return not any(t.failed() for t in self.turns)


class Violation(BaseModel):
    """재작성 단계로 넘기는 지시. instruction은 코드가 템플릿으로 만든다."""

    turn_uid: str
    question_id: QuestionId
    span: str
    instruction: str
    subtype: AttributionSubtype | None = None
    expected_source: str | None = None
