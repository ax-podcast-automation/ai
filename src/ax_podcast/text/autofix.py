"""결정론적 자동 수정 — 고치는 방법이 하나뿐인 것은 코드가 고친다.

"정답이 결정론적이면 검출도 결정론적"의 다음 단계다. 수정 방법까지 결정론적이면
LLM 재작성을 돌릴 이유가 없다. 재작성은 돈이 들고, 지적받지 않은 문장까지 흔든다.

여기서 하는 일은 두 가지뿐이고, 둘 다 **글자를 더하지 않는다.**

    따옴표   `"` `“` `”` `‘` `’` → `'`            표기 문제. 내용이 바뀌지 않는다
    이날     인용 밖의 `이날 ` · `이날, ` 삭제     사실이 늘지 않는다. 수기 보정과 같은 처리

`이날의` 처럼 지우면 문장이 깨지는 형태는 건드리지 않는다 — 그대로 남아
`FORBIDDEN_RELATIVE_DATE` 로 잡힌다.

설계: docs/pipeline/monologue_and_coverage.md §3-4.
"""

from __future__ import annotations

import re

#: 따옴표 표기 통일. P1 카드와 P3 대본이 같은 표를 쓴다.
QUOTE_STYLE = {"“": "'", "”": "'", "‘": "'", "’": "'", '"': "'"}

#: 앞 글자가 한글이 아닐 때만 — 다른 낱말의 일부를 지우지 않는다.
INAL = re.compile(r"(?<![가-힣])이날,?\s+")

FIX_QUOTE_STYLE = "AUTOFIX_QUOTE_STYLE"
FIX_INAL = "AUTOFIX_INAL"


def normalize_quote_style(text: str) -> str:
    """따옴표를 작은따옴표로. 따옴표 외의 글자는 건드리지 않는다."""
    for source, target in QUOTE_STYLE.items():
        text = text.replace(source, target)
    return text


def drop_inal(text: str) -> str:
    """인용 밖의 `이날 ` 을 지운다. 따옴표가 정규화된 텍스트를 받는다.

    작은따옴표로 쪼개면 짝수 번째 조각이 인용 밖이다 (`find_forbidden_relative` 와
    같은 기준). 인용 안은 발화자의 말이라 손대지 않는다.
    """
    pieces = text.split("'")
    for i in range(0, len(pieces), 2):
        pieces[i] = INAL.sub("", pieces[i])
    return "'".join(pieces)


def autofix(text: str) -> tuple[str, list[str]]:
    """자동 수정을 적용하고, 실제로 적용된 수정 코드를 돌려준다."""
    applied: list[str] = []
    quoted = normalize_quote_style(text)
    if quoted != text:
        applied.append(FIX_QUOTE_STYLE)
    fixed = drop_inal(quoted)
    if fixed != quoted:
        applied.append(FIX_INAL)
    return fixed, applied
