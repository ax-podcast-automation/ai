"""P1 — 팩트카드.

파이프라인의 '닫힌 세계'다. P3는 이것만 보고 대본을 쓰고,
J1은 이것 밖의 지식을 존재하지 않는 것으로 취급한다.

`type` 필드가 장식이 아니라는 점이 중요하다.
  OPINION  → J1 Q3 UNATTRIBUTED 검사 대상 (귀속 없이 단언하면 위반)
  QUOTE    → QUOTE_ALTERED 코드 대조 대상 (표현 변형 금지라 문자열 비교가 성립)
  FACT     → 귀속 요구 없음 (요구하면 대본이 `~에 따르면`으로 도배된다)
j1_factuality.md 6장 참고.
"""

from __future__ import annotations

import re
from datetime import date

from pydantic import BaseModel, Field, model_validator

from .common import FactType

FACT_ID = re.compile(r"^A\d{2,}\.F\d{2,}$")


class FactCard(BaseModel):
    fact_id: str = Field(description="A01.F01")
    article_ref: str
    type: FactType
    text: str = Field(description="방송용으로 확정된 형태. 반올림·단위환산은 여기서 끝난다")

    speaker: str | None = Field(
        default=None,
        description="QUOTE/OPINION 필수. `산업통상자원부 김OO 국장` 처럼 소속+이름+직함 풀네임",
    )
    quote: str | None = Field(
        default=None,
        description="QUOTE 전용. 원문 그대로. P3가 복사를 강제받으므로 코드 대조가 가능하다",
    )

    source_unit_ids: list[str] = Field(
        default_factory=list,
        description="이 카드가 어느 원문 문장에서 나왔는가. 검토 화면의 근거 표시 종점",
    )
    absolute_dates: list[date] = Field(
        default_factory=list,
        description="원문의 상대 표현(`지난 4일`)을 절대 날짜로 정규화한 결과. "
        "대본의 상대 표현은 여기서 코드가 다시 만든다 (text.dates.relativize)",
    )

    @model_validator(mode="after")
    def _check_type_fields(self) -> FactCard:
        if not FACT_ID.match(self.fact_id):
            raise ValueError(f"fact_id 형식이 아님: {self.fact_id!r} (예: A01.F01)")
        if self.type in ("QUOTE", "OPINION") and not self.speaker:
            raise ValueError(f"{self.fact_id}: {self.type} 카드는 speaker가 필요하다")
        if self.type == "QUOTE" and not self.quote:
            raise ValueError(f"{self.fact_id}: QUOTE 카드는 quote 원문이 필요하다")
        if self.type != "QUOTE" and self.quote:
            raise ValueError(f"{self.fact_id}: QUOTE가 아닌 카드에 quote를 넣지 말 것")
        return self


class FactSet(BaseModel):
    """기사 한 건의 팩트카드 전체. J1 프롬프트의 프리픽스가 되는 단위다."""

    article_ref: str
    cards: list[FactCard] = Field(default_factory=list)

    def by_id(self, fact_id: str) -> FactCard | None:
        return next((c for c in self.cards if c.fact_id == fact_id), None)

    def of_type(self, t: FactType) -> list[FactCard]:
        return [c for c in self.cards if c.type == t]

    def __len__(self) -> int:
        return len(self.cards)
