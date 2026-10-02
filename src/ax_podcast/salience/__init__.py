"""P1a — 문장 중요도(salience).

`legacy/salience/` 가 기존 P1이었다. 버리지 않고 자리를 옮겼다 — 신설계에서는
P1a 로 남아 P2 선택의 점수 입력이 된다. 자세한 것은 docs/pipeline/p1_facts.md 2장.

`model.py` 는 torch·transformers 를 import 하므로 여기서 끌어오지 않는다.
결정론 단계만 돌리는 테스트와 CLI 가 설치를 요구받지 않게 하기 위해서다.
"""

from .score import (
    MAX_SENTENCES,
    MAX_TOKEN_LENGTH,
    SalienceReport,
    SalienceScorer,
    apply_salience,
    chunked,
)

__all__ = [
    "MAX_SENTENCES",
    "MAX_TOKEN_LENGTH",
    "SalienceReport",
    "SalienceScorer",
    "chunked",
    "apply_salience",
]
