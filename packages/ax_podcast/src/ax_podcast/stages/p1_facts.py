"""P1 — 사실 추출.

  Article  →  FactCard[]  (FACT / QUOTE / OPINION + 날짜 절대화)

type 라벨이 J1 Q3 전체를 지탱한다. 이게 없으면 UNATTRIBUTED도 QUOTE_ALTERED도
판정 자체가 불가능하다.

⚠️ 파이프라인 전체에서 가장 큰 구멍: 팩트카드 자체를 검증하는 단계가 없다.
P1이 원문에서 사실을 잘못 뽑으면 J1은 그 오류를 통과시킨다 — 대본이 카드와
일치하기 때문이다. 향후 과제로 P1 직후 원문↔카드 대조를 둔다.
"""

from __future__ import annotations

from datetime import date

from ..contracts import Article, FactSet


def extract(article: Article, broadcast_date: date) -> FactSet:
    raise NotImplementedError("P1: 재설계 후 착수 (FACT/QUOTE/OPINION)")
