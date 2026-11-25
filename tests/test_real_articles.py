"""실제 기사로 가정을 검증한다.

참고 레퍼런스가 아니라 우리 소재로 재는 것이 목적이다.
fixtures/articles/ 가 늘어나면 여기 수치도 다시 본다.

기사가 두 계열이다. 둘 다 통과해야 한다.

    보도자료 요약형   합쇼체 · 헤더 없음 · 오염 없음 · 1,100자   (교육교부금, 직무발명)
    취재 기사형       평서체 · CMS 헤더 · 이미지/캡션 · 1,600~2,800자  (트로이카, 종말시계)
"""

from pathlib import Path

import pytest

from ax_podcast.stages.p0_ingest import clean, parse
from ax_podcast.text import budget
from ax_podcast.text.dates import find_forbidden_relative

FIXTURES = Path(__file__).parent / "fixtures" / "articles"
ARTICLES = sorted(FIXTURES.glob("*.txt"))

PRESS_RELEASE = ["vou_01_교육교부금", "vou_02_직무발명"]
FIELD_REPORT = ["vou_03_종말시계", "vou_04_트로이카"]


def body_of(stem: str) -> str:
    return parse((FIXTURES / f"{stem}.txt").read_text(encoding="utf-8")).body


# ── 길이 ──────────────────────────────────────────────────────


@pytest.mark.parametrize("path", ARTICLES, ids=lambda p: p.stem)
def test_article_needs_compression_not_expansion(path: Path):
    """모든 기사가 최대 꼭지 예산(3문단)보다 길다.

    팩트가 부족해 지어낼 걱정이 아니라 무엇을 버릴지가 문제다.
    """
    body = parse(path.read_text(encoding="utf-8")).body
    assert len(body) > budget.segment_chars(budget.MAX_PARAGRAPHS)


def test_compression_ratio_varies_widely():
    """압축률이 기사마다 크게 갈린다. P2 선택·L3 발췌의 난이도가 기사마다 다르다.

    종말시계는 원문이 3문단 예산의 다섯 배다.
    """
    budget_chars = budget.segment_chars(budget.MAX_PARAGRAPHS)
    ratios = {s: 1 - budget_chars / len(body_of(s)) for s in (PRESS_RELEASE + FIELD_REPORT)}
    assert ratios["vou_01_교육교부금"] < 0.60
    assert ratios["vou_03_종말시계"] > 0.75
    assert max(ratios.values()) - min(ratios.values()) > 0.20


@pytest.mark.parametrize("n", range(1, 7))
def test_thick_articles_never_exceed_the_upper_bound(n: int):
    """팩트가 많은 기사가 여러 건이어도 3분 30초를 넘지 않는다.

    팩트 밀도는 3문단을 요구하지만 에피소드 예산이 줄인다.
    줄이는 건 내용 누락일 뿐이라 안전하다 (P2c가 recall로 잡는다).
    """
    plan = budget.plan_episode([(f"A{i:02d}", 8) for i in range(1, n + 1)])
    assert plan.seconds <= budget.TARGET_SECONDS[1], plan.human_duration()


def test_cap_tightens_as_sources_grow():
    assert budget.max_paragraphs_for_episode(2) == 3
    assert budget.max_paragraphs_for_episode(3) == 2
    assert budget.max_paragraphs_for_episode(4) == 1
    assert budget.max_paragraphs_for_episode(6) == 1


def test_capping_is_reported_not_silent():
    """줄였으면 알린다. 조용히 깎으면 내용이 사라진 걸 아무도 모른다."""
    plan = budget.plan_episode([(f"A{i:02d}", 8) for i in range(1, 4)])
    assert len(plan.capped) == 3
    assert all(s.capped_from == 3 and s.paragraphs == 2 for s in plan.capped)
    assert "줄여" in (plan.advice() or "")


def test_thin_articles_are_not_capped():
    """팩트가 적으면 상한에 안 걸린다 — 억지로 늘리지 않는다."""
    plan = budget.plan_episode([(f"A{i:02d}", 4) for i in range(1, 4)])
    assert plan.capped == []


# ── 오염 ──────────────────────────────────────────────────────


@pytest.mark.parametrize("stem", PRESS_RELEASE)
def test_press_release_has_no_contamination(stem: str):
    """보도자료 요약형은 깨끗하다. 필터가 멀쩡한 본문을 깎으면 안 된다."""
    p = parse((FIXTURES / f"{stem}.txt").read_text(encoding="utf-8"))
    assert p.dropped == [], f"멀쩡한 본문을 버렸다: {p.dropped}"


@pytest.mark.parametrize("stem", FIELD_REPORT)
def test_field_report_has_contamination_and_it_is_removed(stem: str):
    """취재 기사에는 CMS 헤더·이미지·캡션이 딸려온다."""
    p = parse((FIXTURES / f"{stem}.txt").read_text(encoding="utf-8"))
    assert p.dropped, "오염이 있는데 아무것도 못 잡았다"
    assert "(사진=" not in p.body


def test_clean_removes_bracket_style_caption():
    """복사 방식에 따라 캡션이 대괄호로 올 수도 있다."""
    raw = (
        "정부는 2027년부터 제도를 개편합니다.\n"
        "ⓒ 무단전재 및 재배포 금지\n"
        "[사진 = 교육부 제공]\n"
        "관련 기사 더 보기\n"
        "본문이 이어집니다."
    )
    cleaned, dropped = clean(raw)
    assert len(dropped) == 3
    assert "무단전재" not in cleaned
    assert "본문이 이어집니다." in cleaned


# ── 날짜 ──────────────────────────────────────────────────────


def test_press_release_carries_publisher_relative_date():
    """`지난 8월 21일` — 기사 작성일 기준 표현이 실재한다.

    발행일을 모르면 방송일 기준으로 다시 계산할 수 없다. (레퍼런스 A-1)
    """
    assert "지난 8월 21일" in body_of("vou_01_교육교부금")


def test_field_report_uses_forbidden_relative_expressions():
    """취재 기사에 `이날` 이 나온다.

    기사 독자에게는 명확하지만 청취자는 어느 날인지 모른다.
    P1이 절대 날짜로 정규화해야 하고, 코드가 본문 통과를 막는다.

    같은 기사의 `현재` ("현재 자정 85초 전", "현재 상황을")는 날짜가 아니라 걸리지 않는다 (D5).
    """
    hits = find_forbidden_relative(body_of("vou_03_종말시계"))
    assert "이날" in hits
    assert "현재" not in hits


@pytest.mark.parametrize("stem", PRESS_RELEASE)
def test_press_release_has_no_forbidden_relative(stem: str):
    assert find_forbidden_relative(body_of(stem)) == []


# ── 화자와 인용 ────────────────────────────────────────────────


def test_field_report_has_too_many_speakers_for_one_segment():
    """종말시계에 화자가 12명이다.

    5분 꼭지에 12명을 풀네임으로 소개하면 청취자가 따라오지 못한다.
    P2가 꼭지당 화자를 2~3명으로 골라야 한다.
    """
    import re

    body = body_of("vou_03_종말시계")
    speakers = set(
        re.findall(r"([가-힣]{2,4})\s*(?:\([^)]*\))?\s*(?:의장|교수|회장|위원장|부총장|위원)", body)
    )
    assert len(speakers) >= 8


def test_student_name_carries_major_and_year():
    """`김태욱(응용영어통번역학 2020) 고운위 위원장` — 교내 기사 특유의 표기.

    TTS가 학번을 `이천이십`으로 읽으면 방송이 망가진다.
    P1이 speaker 필드에 넣을 때 정리해야 한다.
    """
    import re

    body = body_of("vou_04_트로이카")
    assert re.search(r"[가-힣]{2,4}\([^)]*\d{4}\)\s*\S+\s*(?:위원장|회장|씨)", body)


def test_mixed_quote_marks_in_one_article():
    """같은 기사에 스마트 따옴표와 직선 따옴표가 섞인다.

    대본 규칙은 작은따옴표 통일이므로, quote 필드에는 따옴표를 뺀 알맹이만
    저장하고 알맹이끼리 대조해야 한다. 따옴표 종류는 표기 문제이지 인용 변형이 아니다.
    """
    body = body_of("vou_03_종말시계")
    assert "“" in body  # 스마트
    assert '"' in body  # 직선


# ── 문체 ──────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "stem,expected",
    [(s, "합쇼체") for s in PRESS_RELEASE] + [(s, "평서체") for s in FIELD_REPORT],
)
def test_two_writing_styles_coexist(stem: str, expected: str):
    """문체가 두 종류다. P3는 둘 다 받아야 한다.

    보도자료 요약형은 이미 방송체이고, 취재 기사형은 신문체다.
    레퍼런스(신문체 → 방송체) 변환 경로가 후자에 필요하다.
    """
    import re

    body = body_of(stem)
    formal = len(re.findall(r"(?:습니다|합니다|입니다)[.\s]", body))
    plain = len(re.findall(r"(?:했다|된다|이다|있다|았다|었다)[.\s]", body))
    assert (expected == "합쇼체") == (formal > plain), f"{stem}: 합쇼 {formal} / 평서 {plain}"
