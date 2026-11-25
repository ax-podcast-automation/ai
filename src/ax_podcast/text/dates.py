"""상대 날짜 표현을 코드가 만든다.

왜 LLM에게 맡기지 않는가
------------------------
기사 작성일 기준 상대 표현("현재 26일")이 방송일로 그대로 넘어오면
청취자는 다른 날짜로 알아듣는다. 레퍼런스 EP04에서 실제로 발생한 오류다
(requirements_from_reference.md A-1).

P1이 원문의 상대 표현을 절대 날짜로 정규화하고,
P3는 절대 날짜만 본 뒤, 대본에 나갈 상대 표현은 이 함수가 만든다.
그러면 "상대 표현이 틀렸는가"를 검증할 일 자체가 없어진다.

`어제 / 그제 / n일 전 / 전날 / 이날 / 현재 n일`은 직접 인용 안에서만 허용한다.

맨 `현재` 는 금지하지 않는다 — "현재 자정 85초 전", "현재 상황을" 처럼 날짜 기준점이
아닌 용법이 대부분이다. 날짜에 붙은 `현재 26일` (EP04 사고 유형)만 막는다.
`이날 ` 은 `text/autofix.py` 가 지우고, 지울 수 없는 형태(`이날의`)만 여기서 걸린다.
(monologue_and_coverage.md §3-4, D5)
"""

from __future__ import annotations

import re
from datetime import date
from typing import Literal

Granularity = Literal["year", "month", "day"]

WEEKDAYS = ["월", "화", "수", "목", "금", "토", "일"]

# 대본 본문에서 금지되는 상대 표현 (직접 인용 안에서만 허용).
FORBIDDEN_RELATIVE = re.compile(r"어제|그제|그저께|전날|이날|현재\s*[0-9]+일|[0-9]+일\s*전")


def format_broadcast_date(d: date) -> str:
    """오프닝 문구용. `2026년 9월 29일 화요일`"""
    return f"{d.year}년 {d.month}월 {d.day}일 {WEEKDAYS[d.weekday()]}요일"


def relativize(target: date, broadcast: date, granularity: Granularity = "day") -> str:
    """방송일 기준으로 대상 날짜를 방송 표현으로 바꾼다.

    허용표 (requirements_from_reference.md R-DATE-02)

        같은 해, 연도만          → 올해
        전년                      → 지난해   (`작년`과 혼용하지 않는다)
        다음 해                   → 내년
        같은 해, 월만            → {M}월
        같은 달, 과거 일         → 지난 {D}일
        같은 달, 미래 일         → 오는 {D}일
        전월                      → 지난달 {D}일
        그 외                     → {M}월 {D}일

    Examples:
        >>> relativize(date(2026, 9, 22), date(2026, 9, 29))
        '지난 22일'
        >>> relativize(date(2026, 8, 28), date(2026, 9, 29))
        '지난달 28일'
        >>> relativize(date(2025, 3, 1), date(2026, 9, 29), 'year')
        '지난해'
    """
    dy = target.year - broadcast.year

    if granularity == "year":
        if dy == 0:
            return "올해"
        if dy == -1:
            return "지난해"
        if dy == 1:
            return "내년"
        return f"{target.year}년"

    if granularity == "month":
        if dy == 0:
            return f"{target.month}월"
        if dy == -1:
            return f"지난해 {target.month}월"
        if dy == 1:
            return f"내년 {target.month}월"
        return f"{target.year}년 {target.month}월"

    # granularity == "day"
    if dy == 0 and target.month == broadcast.month:
        if target.day < broadcast.day:
            return f"지난 {target.day}일"
        if target.day > broadcast.day:
            return f"오는 {target.day}일"
        return f"{target.month}월 {target.day}일"  # 같은 날은 상대 표현을 쓰지 않는다

    # 직전 달
    prev_year, prev_month = (
        (broadcast.year - 1, 12) if broadcast.month == 1 else (broadcast.year, broadcast.month - 1)
    )
    if (target.year, target.month) == (prev_year, prev_month):
        return f"지난달 {target.day}일"

    if dy == 0:
        return f"{target.month}월 {target.day}일"
    return f"{target.year}년 {target.month}월 {target.day}일"


def find_forbidden_relative(text: str) -> list[str]:
    """본문에서 금지 상대 표현을 찾는다. 직접 인용 부분은 제외한다."""
    stripped = re.sub(r"'[^']*'", "", text)
    return FORBIDDEN_RELATIVE.findall(stripped)
