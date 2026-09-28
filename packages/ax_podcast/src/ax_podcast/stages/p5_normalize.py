"""P5 — TTS 정규화.

  P5a [코드]  숫자·단위·약어 한글화       `1,200kg` → `천이백 킬로그램`
  P5b [LLM]   억양 부호 + 쉼표 배치만

P5b를 구두점만 건드리도록 제약하면, 값 손실 검증이
`strip_punct(out) == strip_punct(in)` 한 줄이 된다.
한글 수사 파서(extract_values)를 만들 필요가 없어진다.

이게 J3를 폐기할 수 있는 근거다 — 결정론적 부분은 코드가 하고,
판단이 필요한 부분은 출력을 코드로 검증할 수 있게 자유도를 잘랐다.
"""

from __future__ import annotations

import re

from ..contracts import EpisodeScript

PUNCT = re.compile(r"[.,!?\s]")


def strip_punct(text: str) -> str:
    return PUNCT.sub("", text)


def normalize_numbers(text: str) -> str:
    """P5a — 결정론. 규칙 테이블로 처리한다."""
    raise NotImplementedError("P5a")


def apply_prosody(text: str) -> str:
    """P5b — LLM. 한글 문자 시퀀스는 불변, 구두점만 삽입·교체."""
    raise NotImplementedError("P5b")


def normalize(script: EpisodeScript) -> EpisodeScript:
    raise NotImplementedError("P5")
