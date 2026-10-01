"""파이프라인 전체가 공유하는 기본 타입.

`Origin` / `VerifiedBy` 두 필드가 검증 소관 전체를 정의한다.
이 두 값이 없으면 J1과 J2가 같은 문장을 중복 판정하거나 (캘리브레이션 오염)
아무것도 판정하지 않는다. p4_merge.md 5.4 참고.
"""

from __future__ import annotations

from typing import Literal

# 이 텍스트를 만든 주체.
#   template : 고정 문구 (오프닝/클로징) — 코드가 삽입
#   human    : 사람이 검토 화면에서 고침 — 재판정하지 않는다
Origin = Literal["P0", "P1", "P2", "P3", "P4b", "template", "human"]

# 이 텍스트를 통과시킨 주체. None 이면 아직 미검증.
VerifiedBy = Literal["J1", "J2", "code", "human"] | None

Speaker = Literal["ANCHOR", "REPORTER"]

# 참고 레퍼런스(라디오 뉴스 브리핑) 턴 역할 분류.
#   LEAD_Q    첫 꼭지 도입 — 이전 꼭지가 없으므로 recap/bridge 없음
#   BRIDGE_Q  2번째 꼭지 이후 도입 — recap/bridge/headline/question 4파트
TurnRole = Literal[
    "OPENING",
    "LEAD_Q",
    "BRIDGE_Q",
    "FOLLOWUP_Q",
    "ANSWER",
    "CLOSING",
]

# 꼭지 사이 관계. 인과(`때문에`, `~로 이어지면서`)는 의도적으로 없다.
# 원문에 없는 연결 논리를 앵커가 창작하는 것을 막는다.
# requirements_from_reference.md A-3 참고.
BridgeRelation = Literal["shift", "contrast", "expand"]

# 팩트카드의 내용이 사실인가 의견인가. 귀속 필요 여부를 정한다.
#
# 설계 문서는 FACT / QUOTE / OPINION 세 타입으로 썼으나, 실제 기사를 보니
# 두 축이 직교한다. 직접 인용이면서 의견인 문장이 흔하다:
#
#   황인성 ... 사무총장은 "정부의 직접적인 재정 투자가 필요하다"며
#     → 의견이므로 귀속이 필요하고(OPINION), 직접 인용이므로 문자열 대조 대상이다
#
# 그래서 인용 여부는 type이 아니라 FactCard.quote 필드가 담는다.
#   type == OPINION   → Q3 UNATTRIBUTED 검사 (귀속 없이 단언하면 위반)
#   quote is not None → Q3 QUOTE_ALTERED 검사 (문자열 대조)
FactType = Literal["FACT", "OPINION"]

Verdict = Literal["PASS", "VIOLATION", "ABSTAIN", "REJECTED"]


def is_verified(origin: Origin, verified_by: VerifiedBy) -> bool:
    """이 텍스트가 이미 검증을 통과했는가 — J1/J2 검사 범위 판정용."""
    return verified_by is not None
