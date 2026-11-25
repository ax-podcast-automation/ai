"""상대 날짜 — 레퍼런스 A-1(시간 기준점 오류)이 재발하지 않는지 확인한다."""

from datetime import date

import pytest

from ax_podcast.text.dates import (
    find_forbidden_relative,
    format_broadcast_date,
    relativize,
)

BROADCAST = date(2026, 9, 29)  # 화요일


@pytest.mark.parametrize(
    "target,expected",
    [
        (date(2026, 9, 22), "지난 22일"),
        (date(2026, 9, 30), "오는 30일"),
        (date(2026, 8, 28), "지난달 28일"),
        (date(2026, 7, 4), "7월 4일"),
        (date(2025, 12, 1), "2025년 12월 1일"),
    ],
)
def test_day_granularity(target, expected):
    assert relativize(target, BROADCAST) == expected


@pytest.mark.parametrize(
    "target,expected",
    [
        (date(2026, 1, 1), "올해"),
        (date(2025, 6, 1), "지난해"),
        (date(2027, 3, 1), "내년"),
        (date(2022, 3, 1), "2022년"),
    ],
)
def test_year_granularity(target, expected):
    assert relativize(target, BROADCAST, "year") == expected


def test_month_granularity():
    assert relativize(date(2026, 3, 1), BROADCAST, "month") == "3월"
    assert relativize(date(2025, 3, 1), BROADCAST, "month") == "지난해 3월"


def test_january_broadcast_crosses_year_for_prev_month():
    """1월 방송에서 '지난달'은 작년 12월이다."""
    assert relativize(date(2025, 12, 20), date(2026, 1, 5)) == "지난달 20일"


def test_same_day_uses_absolute():
    """같은 날에는 상대 표현을 쓰지 않는다."""
    assert relativize(BROADCAST, BROADCAST) == "9월 29일"


def test_broadcast_date_format():
    assert format_broadcast_date(BROADCAST) == "2026년 9월 29일 화요일"


def test_hyeonjae_with_a_day_is_still_forbidden():
    """레퍼런스 EP04의 '현재 26일' 유형을 잡는다. 맨 `현재` 를 풀어도 이것은 남는다."""
    assert find_forbidden_relative("현재 26일 뉴욕시장에서는")
    assert find_forbidden_relative("앵커는 전날 5.22%까지 올랐다고 했다")
    assert find_forbidden_relative("3일 전에 발표됐습니다")


def test_forbidden_relative_allowed_inside_quote():
    """직접 인용 안에서는 허용한다 — 발언자가 그렇게 말한 것이므로."""
    assert not find_forbidden_relative("그는 '어제 회의에서 결정했다'고 밝혔습니다")


def test_bare_hyeonjae_is_allowed():
    """맨 `현재` 는 날짜 기준점이 아니다 (D5). 실기사 종말시계의 두 용례."""
    assert not find_forbidden_relative("지구 종말 시계는 현재 자정 85초 전을 가리키고 있다")
    assert not find_forbidden_relative("현재 상황을 엄중하게 보고 있다")


# ── 원문 발췌(L3)의 상대 날짜 — 고쳐 쓰지 않고 뺀다 (계획 P5) ─────────


def test_stale_relative_day_detection():
    """기사 10월 10일에 쓴 "지난 8일"은 10월 30일 방송에서는 맞고 11월 2일 방송에서는 틀리다."""
    from ax_podcast.text.dates import stale_relative

    published = date(2026, 10, 10)
    assert not stale_relative("지난 8일 열렸다", published, date(2026, 10, 30))
    assert stale_relative("지난 8일 열렸다", published, date(2026, 11, 2))
    assert not stale_relative("오는 20일 열린다", published, date(2026, 10, 15))
    assert stale_relative("오는 20일 열린다", published, date(2026, 10, 25))
    # 실기사(농구 플레이오프): "다가오는 7일" 도 같은 표현이다.
    assert stale_relative("다가오는 20일 열린다", published, date(2026, 10, 25))
    assert not stale_relative("다가오는 20일 열린다", published, date(2026, 10, 15))
    assert not stale_relative("지난달 28일 발표했다", date(2026, 10, 5), date(2026, 10, 20))
    assert stale_relative("지난달 28일 발표했다", date(2026, 10, 5), date(2026, 11, 1))


def test_stale_relative_year_and_day_words():
    from ax_podcast.text.dates import stale_relative

    assert stale_relative("올해 처음 열렸다", date(2026, 12, 30), date(2027, 1, 3))
    assert not stale_relative("올해 처음 열렸다", date(2026, 10, 1), date(2026, 10, 3))
    assert stale_relative("오늘 발표했다", date(2026, 10, 1), date(2026, 10, 2))
    assert not stale_relative("오늘날의 대학은", date(2026, 10, 1), date(2026, 10, 2))


def test_relative_dates_inside_quotes_are_the_speakers():
    from ax_podcast.text.dates import stale_relative

    assert not stale_relative("그는 '지난 8일 결정했다'고 말했다", date(2026, 10, 10), date(2026, 11, 2))


def test_unknown_publish_date_is_never_stale():
    """발행일을 모르면 방송일로 가정한 것이다 — 틀려질 근거가 없다."""
    from ax_podcast.text.dates import stale_relative

    assert not stale_relative("지난 8일 열렸다", None, date(2026, 11, 2))


# ── 카드 문장의 날짜를 방송일 기준으로 (실기사: 그로우쿠·농구, 방송 2026-11-26) ──


@pytest.mark.parametrize(
    ("card", "spoken"),
    [
        ("2026년 11월 4일 열린 2026 대학농구 플레이오프", "지난 4일 열린 2026 대학농구 플레이오프"),
        ("2026년 11월 7일 성균관대를 상대로", "지난 7일 성균관대를 상대로"),
        ("2027년 1학기부터 도입될 예정이다", "내년 1학기부터 도입될 예정이다"),
        ("2026년 10월 29일 기준", "지난달 29일 기준"),
        ("2026년에는 학부생을, 2027년 하반기부터는", "올해에는 학부생을, 내년 하반기부터는"),
        ("2025년 3월 개관", "지난해 3월 개관"),
        ("2022년도에는 4강 문턱을", "2022년도에는 4강 문턱을"),
        ("2024년 5월 1일", "2024년 5월 1일"),
    ],
)
def test_broadcast_form(card: str, spoken: str):
    """P1 이 절대 날짜로 바꾼 것을 방송일 기준으로 되돌린다. `이천이십육년 십일월 사일` 로
    읽히지 않게 한다. 1년 넘게 떨어진 연도는 그대로 둔다."""
    from ax_podcast.text.dates import broadcast_form

    assert broadcast_form(card, date(2026, 11, 26)) == spoken
