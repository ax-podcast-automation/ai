"""P0 — 자료 수집·정규화.

  업로드 PDF / URL  →  텍스트  →  기사 경계 분할  →  Article

설계 문서에 통째로 빠져 있던 단계다. 과소평가되기 쉬우나 실제로 가장 지저분하다.

알려진 난점
  - 교내 매거진 PDF 한 건에 기사가 여러 건 들어 있다 (아델란테)
  - 다단 레이아웃은 텍스트 추출 순서가 뒤섞인다 → P1이 문장을 잘못 읽고,
    그 오류는 J1이 절대 잡지 못한다 (닫힌 세계 원칙의 대가)
  - URL 입력은 크롤링 + 본문 추출이라 경로가 하나 더 있다

기사 경계를 어떻게 긋는지가 이후 모든 네임스페이스(A01.T001)를 결정한다.
실물 PDF 파싱 테스트 후 확정할 것.
"""

from __future__ import annotations

from ..contracts import Article, Source


def ingest(sources: list[Source]) -> list[Article]:
    raise NotImplementedError("P0: 실물 PDF 파싱 테스트 후 착수")
