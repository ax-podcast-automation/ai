"""P2 — 아웃라인.

  P2a  결정론적 코드 필터
  P2b  LLM 아웃라인 생성 (꼭지당 Q&A 쌍 수는 길이 예산이 정한다)
  P2c  커버리지 검증 — 카드→대본 방향의 누락·phantom 검사

J1이 대본→카드(precision)를 보고, P2c가 카드→대본(recall)을 본다.
한 판정자에게 두 방향을 시키면 둘 다 흐려진다.
"""

from __future__ import annotations

from ..contracts import FactSet


def outline(facts: FactSet, pairs: int) -> dict:
    raise NotImplementedError("P2")
