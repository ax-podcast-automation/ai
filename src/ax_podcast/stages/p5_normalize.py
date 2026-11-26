"""P5 — TTS 정규화.

  P5a [코드]  숫자·단위·약어 한글화       `1,200kg` → `천이백 킬로그램`
  P5b [LLM]   억양 부호 — **기본값 꺼짐** (아래 실측 참고)

목표는 "읽을 수 있게"가 아니라 **"사람이 말하는 것처럼 들리게"** 다.
그런데 그 목표에 가장 크게 기여하는 것이 판단이 아니라 결정론이었다.

실측이 설계 초안을 뒤집었다
--------------------------
`docs/pipeline/p5_normalize_prompt_draft.md` 는 LLM에게 네 가지를 시켰다.
실제 음성을 만들어 들어본 결과 뒤의 둘이 **역효과**였다.

| 초안 규칙 | 실측 결과 | 결론 |
|---|---|---|
| 1. 숫자·단위 한글화 | 엔진이 `100kg`을 매번 다르게 읽는다 | **P5a 코드로** |
| 2. 영문 약어 한글화 | 같은 문제 | **P5a 코드로** |
| 3. 억양 부호 (`네.` → `네!`) | 과장해서 **음이 꺾인다.** 뉴스에 부적합 | **폐기** |
| 4. 쉼표를 넉넉하게 | 모델이 **이미 알아서 호흡을 끊는다.** 겹치면 끊긴다 | **폐기** |

3·4가 P5b가 하려던 일의 전부였다. 그래서 P5b를 기본값으로 끈다.
`apply_prosody()` 는 남겨두되 호출하지 않는다 — 나중에 쓸 만한 프롬프트를 찾으면
`strip_punct` 불변식이 그 자리에서 값 보존을 검증한다.

P5가 전부 코드가 되면서 J3 폐기 근거가 오히려 단단해졌다. 검증할 변환이 없다.

자연스러움은 어디서 오는가
------------------------
  1. 숫자·단위를 맞게 읽는 것      ← 틀리면 그 순간 기계가 된다. 가장 큰 기여
  2. 모델의 호흡을 방해하지 않는 것  ← 쉼표·묵음을 덧붙이지 않고, 끄는 쉼표는 끊는다
  3. 묶음을 통째로 넘기는 것        ← 문장마다 쪼개면 운율이 끊긴다 (TTS 단계)
  4. 읽을 수 없는 것을 미리 치우는 것 ← 괄호·영문·기호·학번
"""

from __future__ import annotations

import re

from ..contracts import EpisodeScript, Turn
from ..text.korean_numbers import NATIVE_COUNTERS, SINO_DIGITS, read_number, sino

#: 값 보존 비교에서 무시하는 문자. P5b가 건드려도 되는 범위가 이것뿐이다.
PUNCT = re.compile(r"[.,!?\s]")

#: 문장 머리의 짧은 응답어 뒤 쉼표. **실측** — 쉼표를 두면 TTS가 `네` 에서 음을 올리며
#: 끌어서 어색해진다. 느낌표가 음을 꺾은 것과 같은 계열이고 해법도 같다: 끌지 말고 끊는다.
#:
#: 마침표가 종결 억양을 주고 다음 문장을 새로 시작시킨다. 레퍼런스 고정 문구
#: (`네, 그럼 첫 번째 소식입니다.`, `네, 오늘도 중요한 소식들이…`)가 전부 이 모양이라
#: 규칙 하나가 에피소드 전체에 걸린다.
#:
#: 한 음절 응답어에만 적용한다. `맞습니다`·`그렇습니다` 는 이미 종결어미로 끝나 같은
#: 문제가 없고, 넓히면 쉼표가 뜻을 가르는 자리까지 건드린다.
OPENER_COMMA = re.compile(r"(?:\A|(?<=[.?!]\s))(네|예)\s*,\s*")

#: TTS가 읽지 않거나 잘못 읽는 따옴표. 인용 경계는 `~라고 말했습니다`가 이미 표시한다.
QUOTE_MARKS = re.compile(r"[\"'“”‘’]")

#: 기호 단위 → 한글. 영문이 아니므로 약어 안에서 잘못 잡힐 일이 없어 그대로 치환한다.
#: 긴 것부터 맞춰야 `%포인트`가 `%`로 먼저 잡히지 않는다.
SYMBOL_UNITS: tuple[tuple[str, str], ...] = (
    ("%포인트", "퍼센트 포인트"),
    ("%p", "퍼센트 포인트"),
    ("㎸A", "킬로볼트암페어"),
    ("㎸", "킬로볼트"),
    ("㎡", "제곱미터"),
    ("㎢", "제곱킬로미터"),
    ("㎞", "킬로미터"),
    ("㎏", "킬로그램"),
    ("㎝", "센티미터"),
    ("㎜", "밀리미터"),
    ("㎖", "밀리리터"),
    ("℃", "도"),
    ("㎈", "칼로리"),
    ("％", "퍼센트"),
    ("%", "퍼센트"),
    ("$", "달러"),
    ("￦", "원"),
    ("㎥", "세제곱미터"),
)

#: 영문 단위 → 한글. **숫자 뒤에서만** 바꾼다 (_read_units 주석의 JTBC·MBC·KBS 사례).
ASCII_UNITS = {
    "kVA": "킬로볼트암페어",
    "GWh": "기가와트시",
    "MWh": "메가와트시",
    "kWh": "킬로와트시",
    "GHz": "기가헤르츠",
    "MHz": "메가헤르츠",
    "kV": "킬로볼트",
    "km": "킬로미터",
    "kg": "킬로그램",
    "cm": "센티미터",
    "mm": "밀리미터",
    "ml": "밀리리터",
    "GW": "기가와트",
    "MW": "메가와트",
    "kW": "킬로와트",
    "TB": "테라바이트",
    "GB": "기가바이트",
    "MB": "메가바이트",
    "KB": "킬로바이트",
    "Hz": "헤르츠",
    "ha": "헥타르",
    "°C": "도",
}

#: 숫자 뒤에 붙은 영문 단위만 잡는다. 뒤에 영문이 더 붙으면 단위가 아니라 단어다.
#: 긴 것부터 맞춰야 `kWh` 가 `kW` 로 먼저 잡히지 않는다.
ASCII_UNIT = re.compile(
    r"(?<=\d)\s*("
    + "|".join(re.escape(u) for u in sorted(ASCII_UNITS, key=len, reverse=True))
    + r")(?![A-Za-z])"
)

#: 영문 한 글자의 한국어 읽기.
LETTERS = {
    "A": "에이", "B": "비", "C": "씨", "D": "디", "E": "이", "F": "에프", "G": "지",
    "H": "에이치", "I": "아이", "J": "제이", "K": "케이", "L": "엘", "M": "엠",
    "N": "엔", "O": "오", "P": "피", "Q": "큐", "R": "알", "S": "에스", "T": "티",
    "U": "유", "V": "브이", "W": "더블유", "X": "엑스", "Y": "와이", "Z": "지",
}

#: 글자마다 읽지 않고 단어로 읽는 약어. 글자 읽기보다 먼저 맞춘다.
ACRONYM_WORDS = {
    "UN": "유엔",
    "AI": "에이아이",
    "OECD": "오이씨디",
    "GDP": "지디피",
    "CEO": "씨이오",
    "IT": "아이티",
    "TV": "티브이",
    "PC": "피씨",
    "SNS": "에스엔에스",
    "LNG": "엘엔지",
    "DMZ": "디엠지",
    "LH": "엘에이치",
    "R&D": "알앤디",
    "TTS": "티티에스",
    "HBM": "에이치비엠",
    "GPU": "지피유",
    "CPU": "씨피유",
    "NASA": "나사",
    "UNESCO": "유네스코",
    "TROIKA": "트로이카",
}

#: 숫자 뒤에 붙여 읽는 조사. 나머지는 띄운다.
ATTACHED_COUNTERS = frozenset(
    {"년", "월", "일", "원", "주", "차", "호", "절", "주년", "개월", "여"}
)

#: 큰 수 단위. 조사가 아니라 **배수**다. `1만` 은 `일 만` 이 아니라 `만` 이고,
#: `9천억` 은 `구천억` 이다. 조사로 다루면 둘 다 틀린다.
MAGNITUDES = {"천": 1_000, "만": 10_000, "억": 100_000_000, "조": 1_000_000_000_000}

#: 숫자와 함께 읽는 조사 전체. 긴 것부터 맞춘다.
COUNTERS: tuple[str, ...] = tuple(
    sorted(
        NATIVE_COUNTERS
        | {
            "원",
            "년",
            "월",
            "일",
            "초",
            "퍼센트",
            "층",
            "번",
            "위",
            "등",
            "회",
            "교시",
            "개월",
            "주년",
            "인분",
            "여",
            "톤",
            "도",
            "급",
            "종목",
            "종",
            "건",
            "석",
            "점",
            "표",
        },
        key=len,
        reverse=True,
    )
)

#: `8·13 대책`, `3·4베이` — 가운뎃점으로 이은 숫자는 한 자리씩 읽는다.
DOTTED_NUMBERS = re.compile(r"\d+(?:·\d+)+")

#: `2026.09.24`, `2026-09-24`
DATE = re.compile(r"(\d{4})[.\-](\d{1,2})[.\-](\d{1,2})(?!\d)")

#: `11:45`
TIME = re.compile(r"(\d{1,2}):(\d{2})")

#: `8만5000~9만위안`, `5~10%`
RANGE = re.compile(r"(?<=[\d가-힣])\s*[~∼]\s*(?=\d)")

#: `영문(한글)` — 괄호 안 한글만 남긴다.
LATIN_GLOSS = re.compile(r"[A-Za-z][A-Za-z0-9\s\-]*\(\s*([가-힣][가-힣\s]*)\s*\)")

#: `한글(한글)` — 괄호를 버린다. 약어 재진술이라 두 번 읽을 필요가 없다.
KOREAN_PAREN = re.compile(r"(?<=[가-힣])\s*\([^)]{1,30}\)")

#: `18조`, `9천억`, `1만`, `1700만` — 숫자 + 큰 수 단위.
MAGNITUDE = re.compile(r"(\d[\d,]*)\s*(천|만|억|조)")

#: `32대 32`, `64대 61` — 점수·대비. 앞의 `대` 를 고유어 조사(`차 두 대`)로 읽으면
#: `서른두 대 삼십이` 가 된다. 양쪽 다 한자어로 읽는다 (실기사: 농구 플레이오프).
SCORE = re.compile(r"(\d+)\s*대\s*(\d+)(?![\d.])")

#: 숫자 + 조사.
NUMBER_COUNTER = re.compile(
    r"(\d[\d,]*(?:\.\d+)?)\s*(" + "|".join(re.escape(c) for c in COUNTERS) + r")"
)

#: 남은 맨숫자.
BARE_NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")

#: 대문자 약어. `\b` 를 쓰면 `AI와` 의 `AI` 가 잡히지 않는다 — 한글이 단어 문자라
#: 경계가 생기지 않는다. 그래서 영문·숫자만 경계로 본다.
ACRONYM = re.compile(r"(?<![A-Za-z0-9])[A-Z][A-Z0-9&]{1,9}(?![A-Za-z0-9])")

#: 숫자 바로 뒤의 한 글자 단위. 단독으로는 약어일 수 있어 숫자에만 붙여 본다.
SHORT_UNIT = re.compile(r"(?<=\d)\s*(W|V|A|t|L|g|m)(?![A-Za-z])")
SHORT_UNITS = {
    "W": "와트",
    "V": "볼트",
    "A": "암페어",
    "t": "톤",
    "L": "리터",
    "g": "그램",
    "m": "미터",
}


def strip_punct(text: str) -> str:
    """구두점·공백을 지운 알맹이. P5b 값 보존 검증의 전부다."""
    return PUNCT.sub("", text)


# ── P5a ───────────────────────────────────────────────────────────────


def normalize_numbers(text: str) -> str:
    """P5a — 결정론. 읽기를 확정해서 넘긴다.

    순서가 규칙이다. 날짜·시각처럼 **숫자 여러 개가 한 덩어리로 읽히는 것**을 먼저
    처리해야 한다. 맨숫자 변환을 먼저 돌리면 `2026.09.24` 가 `이천이십육 점 영구`로
    망가진다.
    """
    text = QUOTE_MARKS.sub("", text)
    text = OPENER_COMMA.sub(_cut_opener, text)
    text = _strip_parens(text)
    text = DOTTED_NUMBERS.sub(lambda m: _read_dotted(m.group()), text)
    text = DATE.sub(lambda m: _read_date(m), text)
    text = TIME.sub(lambda m: _read_time(m), text)
    text = RANGE.sub("에서 ", text)
    text = _read_units(text)
    text = MAGNITUDE.sub(lambda m: _read_magnitude(m), text)
    text = SCORE.sub(lambda m: f"{sino(int(m.group(1)))} 대 {sino(int(m.group(2)))}", text)
    text = NUMBER_COUNTER.sub(lambda m: _read_counted(m), text)
    # 약어를 맨숫자보다 먼저 읽는다. 나중에 돌리면 `GDDR7` 의 7이 먼저 한글이 되어
    # 약어 패턴에서 빠진다.
    text = _read_acronyms(text)
    text = BARE_NUMBER.sub(lambda m: _read_bare(m.group()), text)
    text = text.replace("·", " ")
    return re.sub(r"\s{2,}", " ", text).strip()


def _read_bare(token: str) -> str:
    cleaned = token.replace(",", "")
    return read_number(cleaned) if "." in cleaned else sino(int(cleaned))


def _read_magnitude(match: re.Match[str]) -> str:
    """`1만` → `만`, `18조` → `십팔조`, `9천억` → `구천억`

    배수를 곱해서 한자어로 읽으면 1 생략 규칙이 저절로 맞는다.
    """
    number, unit = match.group(1).replace(",", ""), match.group(2)
    return sino(int(number) * MAGNITUDES[unit])


def _cut_opener(match: re.Match[str]) -> str:
    """`네, ` → `네. ` — 끌지 말고 끊는다.

    치환 문자열에 역참조를 쓰지 않고 함수로 둔다. 이스케이프가 한 번 꼬이면
    제어문자가 대본에 들어가고, 그건 소리로만 드러난다.
    """
    return f"{match.group(1)}. "


def _strip_parens(text: str) -> str:
    """괄호를 치운다. TTS는 괄호를 읽지 못하고, 안에 든 것은 대개 중복이다.

        ‘2026 TROIKA(트로이카)’      → 2026 트로이카
        고황대회운영위원회(고운위)      → 고황대회운영위원회
        박성근(Hospitality경영학 2023) → 박성근

    첫 줄이 중요하다. 교내 기사는 영문 고유명사에 한글 표기를 괄호로 달아주므로,
    그 한글만 남기면 영문을 읽을 일이 사라진다.
    """
    text = LATIN_GLOSS.sub(lambda m: m.group(1).strip(), text)
    return KOREAN_PAREN.sub("", text)


def _read_dotted(token: str) -> str:
    """`8·13` → `팔일삼`. 날짜가 아니라 사건 이름이므로 자리마다 읽는다."""
    return "".join(sino(int(digit)) for digit in token.replace("·", ""))


#: 달 이름의 불규칙. 6월은 `육월`이 아니라 **유월**, 10월은 `십월`이 아니라 **시월**이다.
#: 한자어 수사를 그대로 붙이면 둘 다 틀린다. 날짜는 뉴스에서 매 꼭지 나오므로 비싸다.
MONTH_READINGS = {6: "유", 10: "시"}


def read_month(month: int) -> str:
    return MONTH_READINGS.get(month, sino(month))


def _read_date(match: re.Match[str]) -> str:
    year, month, day = (int(g) for g in match.groups())
    return f"{sino(year)}년 {read_month(month)}월 {sino(day)}일"


def _read_time(match: re.Match[str]) -> str:
    """시는 고유어, 분은 한자어. `11:45` → `열한 시 사십오 분`"""
    hour, minute = (int(g) for g in match.groups())
    body = f"{read_number(str(hour), '시')} 시"
    return body if minute == 0 else f"{body} {sino(minute)} 분"


def _read_units(text: str) -> str:
    """기호를 한글로. 앞에 공백을 넣어 숫자와 단위가 붙어 읽히지 않게 한다.

    영문 단위는 **숫자 뒤에서만** 바꾼다. 단순 치환을 하면 약어 안에 든 두 글자가
    잡힌다 — 실제로 깨졌던 것들이다.

        JTBC  →  J 테라바이트C      (`TB`)
        MBC   →  메가바이트C         (`MB`)
        KBS   →  킬로바이트S         (`KB`)
        Shanghai → S 헥타르ng 헥타르i  (`ha`)

    뉴스 대본에서 방송사 이름이 깨지는 것은 치명적이라 경계를 둔다. 기호 단위(`%`, `㎸`,
    `℃` 등)는 영문이 아니므로 이 문제가 없고 그대로 치환한다.
    """
    text = SHORT_UNIT.sub(lambda m: " " + SHORT_UNITS[m.group(1)], text)
    text = ASCII_UNIT.sub(lambda m: " " + ASCII_UNITS[m.group(1)], text)
    for symbol, korean in SYMBOL_UNITS:
        text = text.replace(symbol, " " + korean)
    return text


def _read_counted(match: re.Match[str]) -> str:
    """숫자 + 조사. 조사가 체계를 고른다."""
    number, counter = match.group(1), match.group(2)
    if counter == "월" and number.isdigit() and 1 <= int(number) <= 12:
        reading = read_month(int(number))
    elif counter == "분":
        # 숫자로 쓴 `분` 은 뉴스에서 거의 언제나 시간이다 (`경기 종료 2분 전`, `40분 풀타임`).
        # 사람 높임(`세 분`)은 숫자로 쓰는 일이 드물다. 그래서 한자어로 읽는다.
        reading = read_number(number, None)
    else:
        reading = read_number(number, counter)
    joiner = "" if counter in ATTACHED_COUNTERS else " "
    return f"{reading}{joiner}{counter}"


def _read_acronyms(text: str) -> str:
    def convert(match: re.Match[str]) -> str:
        token = match.group()
        if token in ACRONYM_WORDS:
            return ACRONYM_WORDS[token]
        if all(ch in LETTERS or ch == "&" or ch.isdigit() for ch in token):
            return "".join(_letter(ch) for ch in token)
        return token

    return ACRONYM.sub(convert, text)


def _letter(ch: str) -> str:
    if ch == "&":
        return "앤"
    return SINO_DIGITS[int(ch)] if ch.isdigit() else LETTERS[ch]


# ── P5b — 기본값 꺼짐 ────────────────────────────────────────────────

#: 실측에서 음이 꺾인 부호. 넣지 않는다.
FORBIDDEN_PROSODY = re.compile(r"[!?]{1,}$")


def apply_prosody(text: str, provider=None, *, prompt_name: str = "p5b_prosody") -> str:
    """P5b — 구두점만 삽입·교체. **기본 경로가 아니다.**

    실측에서 느낌표는 음을 꺾고, 쉼표를 넉넉히 넣으면 모델이 스스로 넣는 호흡과
    겹쳐 끊긴다. 그래서 파이프라인은 이 함수를 호출하지 않는다.

    남겨두는 이유는 하나다 — 자유도를 구두점으로 잘라 놓았으므로, 나중에 쓸 만한
    프롬프트를 찾으면 `check_value_preserved` 한 줄로 값 보존을 검증할 수 있다.
    한글 수사 파서를 만들 필요가 없다는 그 성질이 이 함수를 지우지 않는 근거다.
    """
    if provider is None:
        return text

    from .. import prompts
    from ..providers import LLMRequest

    response = provider.complete(
        LLMRequest(
            prompt=prompts.render(prompt_name, script=text), temperature=0.0, max_tokens=4096
        )
    )
    candidate = response.text.strip()
    if not check_value_preserved(text, candidate):
        # 값이 바뀌었으면 버린다. 억양을 얻으려고 사실을 잃지 않는다.
        return text
    if FORBIDDEN_PROSODY.search(candidate):
        return text
    return candidate


def check_value_preserved(before: str, after: str) -> bool:
    """구두점만 바뀌었는가. 이 한 줄이 J3를 폐기할 수 있었던 근거다."""
    return strip_punct(before) == strip_punct(after)


# ── 단계 진입점 ───────────────────────────────────────────────────────


def normalize_turn(turn: Turn) -> Turn:
    """턴 하나. `text` 만 읽기용으로 바꾸고 검증 표시는 그대로 둔다.

    J1 판정·L3 원문 대조가 가리키는 문자열은 P4 산출물(`p4/episode_merged.json`)에
    남아 있다. 이 출력은 TTS 입력이지 검증 기록이 아니다.
    """
    return turn.model_copy(update={"text": normalize_numbers(turn.text)})


def apply_reading_rules(text: str, rules: dict[str, str] | None) -> str:
    """방송국 고유명사 읽기 (`Grow-KHU` → `그로우쿠`). 긴 표기부터 바꾼다.

    규칙으로 읽을 수 없는 이름은 방송국에 확인한 읽기를 config 에 둔다
    (`station.reading_rules`). 숫자·약어 변환보다 **먼저** 적용한다 — 나중에 하면
    `Grow-KHU` 가 `Grow-케이에이치유` 로 이미 망가져 있다.
    """
    for written in sorted(rules or {}, key=len, reverse=True):
        text = text.replace(written, rules[written])  # type: ignore[index]
    return text


def normalize(script: EpisodeScript, *, reading_rules: dict[str, str] | None = None) -> EpisodeScript:
    """P5 — 에피소드 전체를 TTS 입력 형태로 바꾼다."""

    def turn(t: Turn) -> Turn:
        if reading_rules:
            t = t.model_copy(update={"text": apply_reading_rules(t.text, reading_rules)})
        return normalize_turn(t)

    return script.model_copy(
        update={
            "opening": [turn(t) for t in script.opening],
            "segments": [
                s.model_copy(update={"turns": [turn(t) for t in s.turns]}) for s in script.segments
            ],
            "closing": [turn(t) for t in script.closing],
        }
    )
