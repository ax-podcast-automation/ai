"""프롬프트 파일 로더.

프롬프트를 코드 문자열이 아니라 파일로 두는 이유는 **해시를 박을 수 있어서**다.

캘리브레이션에서 "이 사람 라벨이 어느 실행, 어느 프롬프트 버전의 출력에 붙었는가"에
답하지 못하면 측정한 숫자를 나중에 못 쓴다. `RunMeta.stage_versions.prompt_hashes`
가 그 답을 담고, 값은 여기서 나온다.

파일을 한 글자만 고쳐도 해시가 달라지므로, 프롬프트를 손본 뒤 재측정하지 않고
앞 숫자와 섞어 쓰는 일이 구조적으로 드러난다.
"""

from __future__ import annotations

import hashlib
from functools import lru_cache
from pathlib import Path

PROMPT_DIR = Path(__file__).resolve().parent

#: 해시 길이. 커밋 해시처럼 눈으로 비교할 수 있을 만큼만.
DIGEST_LENGTH = 12


def path(name: str) -> Path:
    """`p1_extract` → .../prompts/p1_extract.txt"""
    return PROMPT_DIR / f"{name}.txt"


@lru_cache(maxsize=None)
def load(name: str) -> str:
    p = path(name)
    if not p.exists():
        available = sorted(f.stem for f in PROMPT_DIR.glob("*.txt"))
        raise FileNotFoundError(f"프롬프트가 없습니다: {name}. 있는 것: {available}")
    return p.read_text(encoding="utf-8")


@lru_cache(maxsize=None)
def digest(name: str) -> str:
    """프롬프트 내용 해시. 실행 메타데이터에 박는다."""
    body = load(name).encode("utf-8")
    return hashlib.sha256(body).hexdigest()[:DIGEST_LENGTH]


def render(name: str, **values: object) -> str:
    """`str.format` 으로 채운다. 빈 자리가 있으면 그 자리에서 알려준다.

    프롬프트에 자리표시자를 추가하고 호출부를 못 고친 경우, 조용히 `{title}` 이
    그대로 모델에게 가는 것이 가장 나쁘다 — 출력은 그럴듯하고 근거는 비어 있다.
    """
    template = load(name)
    try:
        return template.format(**values)
    except KeyError as e:
        raise KeyError(f"프롬프트 {name} 에 채우지 않은 자리표시자: {e}") from e
