"""J2 — 통합 검증.

J1까지 통과한 문장은 전부 검증을 받았다. 그런데 P4b가 브릿지를 새로 만들면서
아무도 본 적 없는 문장이 대본에 섞인다. J2의 존재 이유는 그 하나다.

  G  브릿지 근거 이탈    → 하드 게이트 (origin == P4b 인 part만)
  N  자연스러움 1~5      → 리포트
  C1 표현 반복 / C2 길이 → 코드 리포트

검증 방법이 J1과 다르다. J2는 입력 설계가 위반을 구조적으로 억제하므로
표본이 작고 위반율이 낮아 Kappa가 무너진다(유병률 역설).
대신 주입 위반 검출률로 잰다. 게이트마다 발생률이 다르므로 검증 방법도 다르다.
"""

from __future__ import annotations

from ..contracts import EpisodeScript


def gate_bridge(prev_last_answer: str, topic_label: str, bridge_text: str) -> bool:
    """두 자료에 없는 내용이 있으면 FAIL."""
    raise NotImplementedError("J2 G")


def naturalness(script: EpisodeScript) -> int:
    """1~5. 한 편의 점수는 의미가 적다. J1 재작성 횟수와 함께 축적해서
    '게이트를 조일 때 무엇을 잃는가'의 근거로 쓴다."""
    raise NotImplementedError("J2 N")


def check_repetition(script: EpisodeScript, n: int = 4, threshold: int = 3) -> list[str]:
    """C1 — 같은 n-gram이 서로 다른 꼭지에서 threshold회 이상.

    임계값은 가정치다. 실제 대본 5편 보고 조정한다.
    """
    raise NotImplementedError("J2 C1")
