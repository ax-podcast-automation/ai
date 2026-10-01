"""P3 — 대본 생성.

팩트카드만 보고 쓴다. 원문 기사를 주지 않는다 — 주면 세상 지식으로
카드 밖 내용을 채우고, 그 경로는 검증되지 않는다.

생성하는 것
  - FOLLOWUP_Q / ANSWER 전부
  - BRIDGE_Q 의 headline / question 파트 (기사 사실을 담으므로 J1 소관)
  - 첫 기사용 lead_summary (어느 기사가 첫 번째인지 P3는 모르므로 모두 생성하고
    P4c가 첫 기사 것만 쓴다)

숫자는 문자 표기로 쓴다 (`4조3363억원`). 한글 읽기 변환은 P5 전용.
"""

from __future__ import annotations

from ..contracts import FactSet, Segment, Violation


def draft(facts: FactSet, outline: dict, pairs: int) -> Segment:
    raise NotImplementedError("P3")


def rewrite(facts: FactSet, segment: Segment, violations: list[Violation]) -> Segment:
    """J1 FAIL 시 재작성.

    턴 단위로만 다시 만들면 앵커 질문 ↔ 리포터 답변 짝이 깨진다.
    꼭지 전체를 재생성하되 문제 span과 지시를 주입한다.
    """
    raise NotImplementedError("P3 rewrite")
