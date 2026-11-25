"""파이프라인 전체가 공유하는 기본 타입.

`Origin` / `VerifiedBy` 두 필드가 검증 소관 전체를 정의한다.
이 두 값이 없으면 같은 문장을 두 번 판정하거나 (캘리브레이션 오염)
아무것도 판정하지 않는다.
"""

from __future__ import annotations

from typing import Literal

# 이 텍스트를 만든 주체.
#   P0       : 원문 문장 그대로 — L3 원문 발췌 (monologue_and_coverage.md §3-3)
#   P3       : LLM 낭독 원고 — J1 이 판정
#   template : 고정 문구 (오프닝/전환/클로징) — 코드가 삽입
#   human    : 사람이 검토 화면에서 고침 — 재판정하지 않는다
Origin = Literal["P0", "P1", "P2", "P3", "template", "human"]

# 이 텍스트를 통과시킨 주체. None 이면 아직 미검증.
#   code : 고정 문구, 또는 원문 부분문자열 대조를 통과한 L3 발췌
VerifiedBy = Literal["J1", "code", "human"] | None

# 1인 낭독. 대담(ANCHOR/REPORTER)은 태그 `dialogue-v1` 에 있다.
Speaker = Literal["ANNOUNCER"]

#   OPENING     방송국 고정 멘트 (config)
#   TRANSITION  기사 사이 전환 멘트 — "첫 번째 소식입니다." (config 템플릿)
#   NEWS        기사 문단. 꼭지의 첫 문단이 리드
#   CLOSING     방송국 고정 멘트 (config)
TurnRole = Literal["OPENING", "TRANSITION", "NEWS", "CLOSING"]

# 꼭지가 폴백 사다리의 어느 단계에서 나왔는가 (§3).
#   L0 초안 통과 · L1 지적 문단만 재작성 · L2 걸린 문장 삭제 · L3 원문 발췌
Level = Literal["L0", "L1", "L2", "L3"]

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
