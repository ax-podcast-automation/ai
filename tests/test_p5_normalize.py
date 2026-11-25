"""P5 — TTS 정규화.

목표는 "읽을 수 있게"가 아니라 **"사람이 말하는 것처럼 들리게"** 다. 그런데 그 목표에
가장 크게 기여하는 것이 판단이 아니라 결정론이었다 — 숫자를 틀리게 읽는 순간
사람 목소리가 아니게 된다.

실측이 설계 초안을 뒤집었다. 초안이 LLM에게 시킨 네 가지 중 뒤의 둘이 역효과였다.

    3. 억양 부호 (`네.` → `네!`)  → 음이 꺾인다. 뉴스에 부적합
    4. 쉼표를 넉넉하게             → 모델이 이미 호흡을 끊는다. 겹치면 끊긴다

그 둘이 P5b가 하려던 일의 전부였으므로 P5b를 기본값으로 끈다.
"""

from __future__ import annotations

import pytest

from ax_podcast.contracts import EpisodeScript, Segment, Turn
from ax_podcast.providers.fake import FakeProvider
from ax_podcast.stages import p5_normalize as p5
from ax_podcast.text.korean_numbers import native, read_number, sino

# ── 한자어 수사 ───────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("value", "reading"),
    [
        (0, "영"),
        (1, "일"),
        (10, "십"),
        (11, "십일"),
        (20, "이십"),
        (100, "백"),
        (101, "백일"),
        (1000, "천"),
        (1234, "천이백삼십사"),
        (2026, "이천이십육"),
        (10_000, "만"),
        (20_260, "이만이백육십"),
        (100_000_000, "일억"),
        (900_000_000_000, "구천억"),
        (4_336_300_000_000, "사조삼천삼백육십삼억"),
    ],
)
def test_sino_reading(value: int, reading: str):
    """십·백·천 앞의 1은 읽지 않는다. `만`도 생략하고 `억`·`조`는 남긴다."""
    assert sino(value) == reading


@pytest.mark.parametrize(
    ("value", "reading"),
    [
        (1, "한"),
        (2, "두"),
        (3, "세"),
        (4, "네"),
        (5, "다섯"),
        (10, "열"),
        (11, "열한"),
        (15, "열다섯"),
        (20, "스무"),
        (21, "스물한"),
        (25, "스물다섯"),
        (99, "아흔아홉"),
    ],
)
def test_native_attributive_reading(value: int, reading: str):
    """조사 앞에서는 모양이 바뀐다. `하나 개`가 아니라 `한 개`다."""
    assert native(value) == reading


def test_native_changes_only_the_last_place():
    assert native(21) == "스물한"
    assert native(20) == "스무"
    assert native(25) == "스물다섯"


def test_native_falls_back_to_sino_above_99():
    """고유어는 99까지다. `250여 명`이 `이백오십여 명`인 이유다."""
    assert native(100) == sino(100)
    assert read_number("250", "명") == "이백오십"


def test_counter_picks_the_system():
    """같은 15가 조사에 따라 달라진다. 틀리면 듣는 사람이 바로 알아차린다."""
    assert read_number("15", "명") == "열다섯"
    assert read_number("15", "퍼센트") == "십오"


def test_decimal_is_read_digit_by_digit():
    """소수부를 묶어 읽으면 숫자가 달라진다. `0.113` 은 `영 점 일일삼`이다."""
    assert read_number("0.113") == "영 점 일일삼"
    assert read_number("20.7") == "이십 점 칠"


# ── P5a — 레퍼런스가 요구한 케이스 (R-NUM-04) ────────────────────────


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("1만㎸A", "만 킬로볼트암페어"),
        ("765㎸", "칠백육십오 킬로볼트"),
        ("84GB", "팔십사 기가바이트"),
        ("GDDR7", "지디디알칠"),
        ("3·4베이", "삼사베이"),
        ("8·13 대책", "팔일삼 대책"),
        ("5박7일", "오박칠일"),
        ("9천피", "구천피"),
    ],
)
def test_reference_unit_cases(raw: str, expected: str):
    assert p5.normalize_numbers(raw) == expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("20.7%", "이십 점 칠 퍼센트"),
        ("0.113%포인트", "영 점 일일삼 퍼센트 포인트"),
        ("1,200kg", "천이백 킬로그램"),
        ("600W", "육백 와트"),
        ("18조 9천억원", "십팔조 구천억원"),
        ("4조3363억원", "사조삼천삼백육십삼억원"),
        ("15명", "열다섯 명"),
        ("7개", "일곱 개"),
        ("250여 명", "이백오십여 명"),
        ("2027년", "이천이십칠년"),
        ("85초", "팔십오 초"),
    ],
)
def test_real_article_numbers(raw: str, expected: str):
    assert p5.normalize_numbers(raw) == expected


def test_magnitude_is_not_a_counter():
    """`1만`을 조사로 다루면 `일 만`이 된다. 배수로 곱해 읽어야 `만`이 나온다."""
    assert p5.normalize_numbers("1만") == "만"
    assert p5.normalize_numbers("1700만") == "천칠백만"
    assert p5.normalize_numbers("8만5000") == "팔만오천"


def test_date_and_time():
    """숫자 여러 개가 한 덩어리로 읽히는 것을 먼저 처리해야 한다."""
    assert p5.normalize_numbers("2026.09.18") == "이천이십육년 구월 십팔일"
    assert p5.normalize_numbers("2026-09-24") == "이천이십육년 구월 이십사일"
    assert p5.normalize_numbers("11:45") == "열한 시 사십오 분"


def test_hour_is_native_and_minute_is_sino():
    """`10시 10분`이 `열 시 십 분`이다. 이걸 틀리면 바로 들린다."""
    assert p5.normalize_numbers("10:10") == "열 시 십 분"


def test_date_is_not_read_as_a_decimal():
    """맨숫자 변환을 먼저 돌리면 `2026.09.24`가 `이천이십육 점 영구`로 망가진다."""
    assert "점" not in p5.normalize_numbers("2026.09.24")


def test_range_becomes_eseo():
    assert p5.normalize_numbers("5~10%") == "오에서 십 퍼센트"


# ── P5a — 읽을 수 없는 것을 치운다 ───────────────────────────────────


def test_acronym_is_read_letter_by_letter():
    assert p5.normalize_numbers("GDP 성장률") == "지디피 성장률"
    assert p5.normalize_numbers("R&D 투자") == "알앤디 투자"


def test_acronym_followed_by_hangul_is_caught():
    """`\\b`를 쓰면 `AI와`의 AI가 잡히지 않는다 — 한글이 단어 문자라 경계가 없다."""
    assert p5.normalize_numbers("AI와 반도체") == "에이아이와 반도체"
    assert p5.normalize_numbers("OECD에서 발표한") == "오이씨디에서 발표한"


def test_known_acronym_is_read_as_a_word():
    assert p5.normalize_numbers("UN 세계평화의 날") == "유엔 세계평화의 날"


def test_latin_gloss_keeps_only_the_korean():
    """교내 기사는 영문 고유명사에 한글 표기를 괄호로 달아준다. 그걸 쓰면 영문이 사라진다."""
    assert p5.normalize_numbers("‘2026 TROIKA(트로이카)’") == "이천이십육 트로이카"


def test_korean_paren_is_dropped():
    """약어 재진술이라 두 번 읽을 필요가 없다."""
    assert p5.normalize_numbers("고황대회운영위원회(고운위)") == "고황대회운영위원회"


def test_student_id_paren_is_dropped():
    """TTS가 학번을 `이천이십`으로 읽으면 방송이 망가진다."""
    assert p5.normalize_numbers("김태욱(응용영어통번역학 2020) 위원장") == "김태욱 위원장"


def test_quote_marks_are_removed():
    """인용 경계는 `~라고 말했습니다`가 이미 표시한다."""
    assert "'" not in p5.normalize_numbers("'투자가 필요하다'고 말했습니다")


def test_middle_dot_becomes_a_space():
    assert p5.normalize_numbers("초·중·고등학교") == "초 중 고등학교"
    assert p5.normalize_numbers("교육·인재 분야") == "교육 인재 분야"


# ── 끄는 쉼표를 끊는다 ───────────────────────────────────────────────


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("네, 그럼 첫 번째 소식입니다.", "네. 그럼 첫 번째 소식입니다."),
        ("네, 오늘도 중요한 소식들이 기다리고 있습니다.", "네. 오늘도 중요한 소식들이 기다리고 있습니다."),
        ("네, 고생하셨습니다.", "네. 고생하셨습니다."),
        ("예, 그렇습니다.", "예. 그렇습니다."),
    ],
)
def test_opener_comma_becomes_a_full_stop(raw: str, expected: str):
    """실측 — `네,` 의 쉼표가 TTS를 음을 올리며 끌게 만든다.

    느낌표가 음을 꺾은 것과 같은 계열이고 해법도 같다: 끌지 말고 끊는다.
    레퍼런스 고정 문구가 전부 이 모양이라 규칙 하나가 에피소드 전체에 걸린다.
    """
    assert p5.normalize_numbers(raw) == expected


def test_opener_rule_applies_after_a_sentence_end_too():
    assert p5.normalize_numbers("앞 문장입니다. 네, 맞습니다.") == "앞 문장입니다. 네. 맞습니다."


def test_opener_rule_leaves_mid_sentence_commas_alone():
    """문장 머리가 아니면 쉼표가 뜻을 가르는 자리일 수 있다."""
    assert p5.normalize_numbers("그렇다면 네, 알겠습니다.") == "그렇다면 네, 알겠습니다."


def test_opener_rule_is_limited_to_one_syllable_responses():
    """`맞습니다`·`그렇습니다` 는 이미 종결어미로 끝나 같은 문제가 없다."""
    assert p5.normalize_numbers("맞습니다, 하락세입니다.") == "맞습니다, 하락세입니다."


def test_no_control_characters_leak_into_the_script():
    """역참조 이스케이프가 한 번 꼬여 제어문자가 들어갔었다. 소리로만 드러나는 사고다."""
    out = p5.normalize_numbers("네, 그럼 첫 번째 소식입니다. 20.7%입니다.")
    assert all(ord(ch) >= 32 for ch in out), repr(out)


# ── P5b — 기본값 꺼짐 ────────────────────────────────────────────────


def test_prosody_is_off_without_a_provider():
    """실측에서 역효과였다. 파이프라인은 이 함수를 호출하지 않는다."""
    text = "네, 오늘도 중요한 소식들이 기다리고 있습니다."
    assert p5.apply_prosody(text) == text


def test_prosody_rejects_changed_values():
    """억양을 얻으려고 사실을 잃지 않는다."""
    text = "교부금은 이십 점 칠 퍼센트입니다."
    tampered = FakeProvider(response="교부금은 삼십 점 오 퍼센트입니다.")
    assert p5.apply_prosody(text, tampered) == text


def test_prosody_accepts_punctuation_only_changes():
    text = "천구백칠십이년 도입 이후 교부금은 내국세의 이십 점 칠 퍼센트를 배분해 왔습니다."
    commaed = FakeProvider(response=text.replace("이후", "이후,"))
    assert p5.apply_prosody(text, commaed) == text.replace("이후", "이후,")


def test_prosody_rejects_exclamation_marks():
    """`네!` 처럼 바꾸면 음이 과장되게 꺾인다. 실측값이다."""
    text = "네, 오늘도 중요한 소식들이 기다리고 있습니다."
    shouty = FakeProvider(response="네! 오늘도 중요한 소식들이 기다리고 있습니다!")
    assert p5.apply_prosody(text, shouty) == text


def test_value_preservation_is_one_line():
    """이 한 줄이 J3를 폐기할 수 있었던 근거다. 한글 수사 파서를 만들 필요가 없다."""
    assert p5.check_value_preserved("가 나 다.", "가, 나 다!")
    assert not p5.check_value_preserved("가 나 다.", "가 나 라.")


def test_prompt_forbids_the_disproven_rules():
    """프롬프트에 폐기된 규칙이 남아 있으면 언젠가 다시 켜진다."""
    from ax_podcast import prompts

    body = prompts.load("p5b_prosody")
    assert "느낌표를 쓰지 마십시오" in body
    assert "넉넉하게 넣지 마십시오" in body


# ── 단계 진입점 ───────────────────────────────────────────────────────


def script_of() -> EpisodeScript:
    return EpisodeScript(
        episode_id="E1",
        run_id="r1",
        opening=[
            Turn(
                turn_uid="X.OPEN.1",
                role="OPENING",
                origin="template",
                verified_by="code",
                text="가장 빠르고 정확한 오늘의 소식, 둥실둥실. 2026년 9월 29일 화요일입니다.",
            )
        ],
        segments=[
            Segment(
                segment_id="S01",
                article_ref="A01",
                order=1,
                topic_label="교육교부금",
                turns=[
                    Turn(
                        turn_uid="A01.P01",
                        article_ref="A01",
                        role="NEWS",
                        origin="P3",
                        verified_by="J1",
                        text="첫 번째 소식입니다. 20.7%가 배분됩니다.",
                        fact_ids=["A01.F01"],
                    )
                ],
            )
        ],
        closing=[
            Turn(
                turn_uid="X.CLOSE.1",
                role="CLOSING",
                origin="template",
                verified_by="code",
                text="오늘 준비한 소식은 여기까지입니다.",
            )
        ],
    )


def test_normalize_covers_opening_segments_and_closing():
    normalized = p5.normalize(script_of())
    assert "이천이십육년 구월 이십구일" in normalized.opening[0].text
    assert "이십 점 칠 퍼센트" in normalized.segments[0].turns[0].text
    assert normalized.closing[0].text == "오늘 준비한 소식은 여기까지입니다."


def test_normalize_does_not_touch_verification_marks():
    normalized = p5.normalize(script_of())
    assert normalized.segments[0].turns[0].verified_by == "J1"
    assert normalized.opening[0].verified_by == "code"


# ── 약어 안의 단위 (회귀) ──────────────────────────────────────────────


def test_broadcaster_names_survive_unit_conversion():
    """`JTBC` 가 `J 테라바이트C` 가 되던 버그.

    단위를 단순 치환하면 약어 안의 두 글자가 잡힌다. 뉴스 대본에서 방송사 이름이
    깨지는 것은 치명적이라 영문 단위는 숫자 뒤에서만 바꾼다.
    """
    assert p5.normalize_numbers("저희 JTBC는") == "저희 제이티비씨는"
    assert p5.normalize_numbers("MBC 뉴스") == "엠비씨 뉴스"
    assert p5.normalize_numbers("KBS 보도") == "케이비에스 보도"


def test_english_words_are_not_eaten_by_units():
    """`Shanghai` 가 `S 헥타르ng 헥타르i` 가 되던 버그 (`ha`)."""
    assert p5.normalize_numbers("Shanghai 공항") == "Shanghai 공항"


def test_units_still_convert_after_numbers():
    """경계를 넣었다고 단위 변환이 죽으면 안 된다."""
    cases = {
        "1,200kg": "천이백 킬로그램",
        "2TB": "이 테라바이트",
        "512MB": "오백십이 메가바이트",
        "5kWh": "오 킬로와트시",
        "100km": "백 킬로미터",
        "10ha": "십 헥타르",
        "60Hz": "육십 헤르츠",
        "25°C": "이십오 도",
    }
    for raw, expected in cases.items():
        assert p5.normalize_numbers(raw) == expected, raw


# ── 달 이름의 불규칙 (회귀) ────────────────────────────────────────────


def test_june_and_october_are_irregular():
    """6월은 `육월`이 아니라 유월, 10월은 `십월`이 아니라 시월이다."""
    assert p5.normalize_numbers("6월") == "유월"
    assert p5.normalize_numbers("10월") == "시월"


def test_other_months_are_regular():
    for month, expected in [(1, "일월"), (5, "오월"), (9, "구월"), (11, "십일월"), (12, "십이월")]:
        assert p5.normalize_numbers(f"{month}월") == expected


def test_date_form_uses_the_same_month_readings():
    assert p5.normalize_numbers("2026.06.05") == "이천이십육년 유월 오일"
    assert p5.normalize_numbers("2026.10.30") == "이천이십육년 시월 삼십일"


# ── 실기사(농구 플레이오프·그로우쿠)에서 나온 읽기 ─────────────────────


@pytest.mark.parametrize(
    ("written", "spoken"),
    [
        ("32대 32 동점", "삼십이 대 삼십이 동점"),
        ("64대 61로 승리", "육십사 대 육십일로 승리"),
        ("3대 1로", "삼 대 일로"),
        ("차량 2대가", "차량 두 대가"),
    ],
)
def test_score_is_read_in_sino_on_both_sides(written: str, spoken: str):
    """점수의 `대` 를 고유어 조사로 읽으면 `서른두 대 삼십이` 가 된다."""
    assert p5.normalize_numbers(written) == spoken


@pytest.mark.parametrize(
    ("written", "spoken"),
    [("경기 종료 2분 전까지", "경기 종료 이 분 전까지"), ("40분 풀타임", "사십 분 풀타임")],
)
def test_written_minutes_are_sino(written: str, spoken: str):
    """숫자로 쓴 `분` 은 시간이다. `두 분 전` 은 사람 높임으로 들린다."""
    assert p5.normalize_numbers(written) == spoken


def test_station_reading_rules_come_before_acronyms():
    """규칙으로 못 읽는 고유명사는 방송국에 확인한 읽기를 쓴다. 약어 변환보다 먼저."""
    rules = {"Grow-KHU": "그로우쿠", "Aladdin알라딘": "알라딘"}
    assert p5.apply_reading_rules("Grow-KHU는 Aladdin알라딘과 다릅니다", rules) == "그로우쿠는 알라딘과 다릅니다"
    script = script_of()
    script.segments[0].turns[0] = script.segments[0].turns[0].model_copy(
        update={"text": "Grow-KHU가 KHU와 함께 도입됩니다."}
    )
    normalized = p5.normalize(script, reading_rules=rules)
    assert normalized.segments[0].turns[0].text == "그로우쿠가 케이에이치유와 함께 도입됩니다."
