"""한국어 수사 읽기 — 결정론.

TTS가 숫자를 틀리게 읽으면 그 순간 사람 목소리가 아니게 된다. 다른 어떤 손질보다
먼저 맞춰야 하는 것이고, 정답이 규칙으로 정해져 있으므로 코드가 한다.

왜 TTS에 맡기지 않는가
---------------------
엔진마다 다르게 읽는다. `100kg` 하나를 두고 "백 케이지" / "백 크" / "백 킬로그램"이
갈린다. 우리는 한 엔진을 쓰지만, 그 엔진이 한국어 수사를 어떻게 읽을지에 방송 품질을
걸 수 없다. 읽기를 확정해서 넘기면 그 자리에서 변수가 사라진다.

두 체계가 있고 조사가 고른다
--------------------------
    한자어   일 이 삼 …     단위·날짜·금액·비율      15% → 십오 퍼센트
    고유어   하나 둘 셋 …   사람·개수·시각          15명 → 열다섯 명

같은 `10`이 `10시 10분`에서 `열 시 십 분`이 된다. 시는 고유어, 분은 한자어다.
이걸 틀리면 듣는 사람이 바로 알아차린다.

고유어는 99까지만 쓴다. 그 위는 조사가 고유어 계열이어도 한자어로 읽는다
(`250여 명` → `이백오십여 명`). 실기사에 그대로 나오는 형태다.
"""

from __future__ import annotations

#: 한자어 숫자.
SINO_DIGITS = ("영", "일", "이", "삼", "사", "오", "육", "칠", "팔", "구")

#: 4자리 그룹 안의 자리.
SINO_PLACES = ("", "십", "백", "천")

#: 4자리마다 붙는 큰 단위.
SINO_GROUPS = ("", "만", "억", "조", "경")

#: 고유어 1~9.
NATIVE_ONES = ("", "하나", "둘", "셋", "넷", "다섯", "여섯", "일곱", "여덟", "아홉")

#: 고유어 10~90.
NATIVE_TENS = ("", "열", "스물", "서른", "마흔", "쉰", "예순", "일흔", "여든", "아흔")

#: 조사 앞에서 모양이 바뀌는 고유어. `하나 개`가 아니라 `한 개`다.
NATIVE_ATTRIBUTIVE = {"하나": "한", "둘": "두", "셋": "세", "넷": "네", "스물": "스무"}

#: 고유어로 읽는 조사. 사람·개수·시각 계열이다.
NATIVE_COUNTERS = frozenset(
    {
        "명",
        "분",  # 사람 높임 (`세 분`). 시간의 `분`과 충돌하므로 호출부가 가른다
        "사람",
        "개",
        "가지",
        "살",
        "마리",
        "권",
        "대",
        "채",
        "척",
        "켤레",
        "송이",
        "자루",
        "그릇",
        "병",
        "잔",
        "군데",
        "곳",
        "차례",
        "시",
        "달",
        "해",
        "주",
        "배",
        "판",
        "줄",
        "쌍",
    }
)

#: 고유어 상한. 넘으면 한자어로 읽는다.
NATIVE_MAX = 99


def sino(value: int) -> str:
    """한자어 수사. `2026` → `이천이십육`

    1은 자리 앞에서 생략한다 — `일십`이 아니라 `십`이다. 큰 단위도 같은 규칙을 따르되
    `만`만 생략하고 `억`·`조`는 남긴다. 방송에서 10000은 `만`, 100000000은 `일억`이다.
    """
    if value == 0:
        return SINO_DIGITS[0]
    if value < 0:
        return "마이너스 " + sino(-value)

    groups: list[int] = []
    remaining = value
    while remaining:
        groups.append(remaining % 10000)
        remaining //= 10000

    chunks: list[str] = []
    for index in range(len(groups) - 1, -1, -1):
        group = groups[index]
        if group == 0:
            continue
        body = _sino_group(group)
        unit = SINO_GROUPS[index] if index < len(SINO_GROUPS) else ""
        # `만`은 1을 생략하고 `억`·`조`는 남긴다.
        if group == 1 and unit == "만":
            body = ""
        chunks.append(f"{body}{unit}")
    return "".join(chunks)


def _sino_group(group: int) -> str:
    """4자리 이하 한 묶음. `1234` → `천이백삼십사`"""
    out: list[str] = []
    for place in range(3, -1, -1):
        digit = (group // 10**place) % 10
        if digit == 0:
            continue
        # 십·백·천 앞의 1은 읽지 않는다.
        head = "" if digit == 1 and place > 0 else SINO_DIGITS[digit]
        out.append(f"{head}{SINO_PLACES[place]}")
    return "".join(out)


def native(value: int, *, attributive: bool = True) -> str:
    """고유어 수사. `15` → `열다섯`, `21` → `스물한`(조사 앞)

    Args:
        attributive: 조사가 뒤따르는가. `하나 개`가 아니라 `한 개`다.
    """
    if not 1 <= value <= NATIVE_MAX:
        return sino(value)

    tens, ones = divmod(value, 10)
    head = NATIVE_TENS[tens]
    tail = NATIVE_ONES[ones]

    if attributive:
        # 변형은 **마지막 자리**에만 일어난다. `스물하나` → `스물한`, `스물` → `스무`
        if tail:
            tail = NATIVE_ATTRIBUTIVE.get(tail, tail)
        else:
            head = NATIVE_ATTRIBUTIVE.get(head, head)
    return f"{head}{tail}"


def read_integer(value: int, counter: str | None = None, *, attributive: bool = True) -> str:
    """조사를 보고 체계를 고른다. 조사가 없으면 한자어다."""
    if counter and counter in NATIVE_COUNTERS and 1 <= value <= NATIVE_MAX:
        return native(value, attributive=attributive)
    return sino(value)


def read_decimal(digits: str) -> str:
    """소수부는 한 자리씩 읽는다. `113` → `일일삼`

    `0.113%포인트`가 `영 점 일일삼 퍼센트 포인트`가 되는 자리다. 소수부를 묶어 읽으면
    (`백십삼`) 숫자가 달라진다.
    """
    return "".join(SINO_DIGITS[int(ch)] for ch in digits if ch.isdigit())


def read_number(text: str, counter: str | None = None, *, attributive: bool = True) -> str:
    """`1,200` `20.7` `2026` 같은 숫자 문자열 하나를 읽는다."""
    cleaned = text.replace(",", "").strip()
    if not cleaned:
        return ""

    negative = cleaned.startswith("-")
    cleaned = cleaned.lstrip("-")

    if "." in cleaned:
        whole, _, frac = cleaned.partition(".")
        head = sino(int(whole)) if whole else SINO_DIGITS[0]
        body = f"{head} 점 {read_decimal(frac)}"
    else:
        body = read_integer(int(cleaned), counter, attributive=attributive)

    return ("마이너스 " + body) if negative else body
