"""실제 VOU 기사로 가정을 검증한다.

레퍼런스(매일경제)가 아니라 우리 소재로 재는 것이 목적이다.
fixtures/articles/ 의 기사가 늘어나면 여기 수치도 다시 본다.
"""

from pathlib import Path

import pytest

from ax_podcast.stages.p0_ingest import clean
from ax_podcast.text import budget
from ax_podcast.text.dates import find_forbidden_relative

FIXTURES = Path(__file__).parent / "fixtures" / "articles"
ARTICLES = sorted(FIXTURES.glob("*.txt"))


def load(p: Path) -> tuple[str, str]:
    title, body = p.read_text(encoding="utf-8").split("\n", 1)
    return title.strip(), body.strip()


@pytest.mark.parametrize("path", ARTICLES, ids=lambda p: p.stem)
def test_article_fits_one_segment(path: Path):
    """기사 한 건이 꼭지 하나에 담긴다 — 쪼개지 않아도 된다.

    원문이 최대 꼭지 예산(Q&A 4쌍)보다 약간 길다. 즉 확장이 아니라 압축이다.
    """
    _, body = load(path)
    assert 1_000 <= len(body) <= 2_000, "이 범위를 벗어나면 예산 가정을 다시 본다"
    assert len(body) > budget.segment_chars(4), "원문이 꼭지 예산보다 길어야 압축 문제가 된다"


def test_thick_articles_stay_in_target_by_capping():
    """팩트가 많은 기사가 여러 건이어도 창 안에 머문다.

    팩트 밀도는 4쌍을 요구하지만 에피소드 예산이 줄인다.
    줄이는 건 내용 누락일 뿐이라 안전하다 (P2c가 recall로 잡는다).
    """
    thick = 8  # 팩트카드 8장 → 팩트 밀도상 Q&A 4쌍

    for n in (3, 4, 5, 6):
        plan = budget.plan_episode([(f"A{i:02d}", thick) for i in range(1, n + 1)])
        assert plan.in_target, f"{n}건이 창 밖: {plan.human_duration()}"


def test_cap_tightens_as_sources_grow():
    """자료가 많을수록 기사당 분량이 줄어든다."""
    assert budget.max_pairs_for_episode(3) == 4
    assert budget.max_pairs_for_episode(4) == 3
    assert budget.max_pairs_for_episode(6) == 2


def test_capping_is_reported_not_silent():
    """줄였으면 사용자에게 알린다. 조용히 깎으면 내용이 사라진 걸 아무도 모른다."""
    plan = budget.plan_episode([(f"A{i:02d}", 8) for i in range(1, 5)])
    assert len(plan.capped) == 4
    assert all(s.capped_from == 4 and s.pairs == 3 for s in plan.capped)
    assert "줄여" in (plan.advice() or "")


def test_thin_articles_are_not_capped():
    """팩트가 적으면 상한에 안 걸린다 — 억지로 늘리지 않는다."""
    plan = budget.plan_episode([(f"A{i:02d}", 4) for i in range(1, 4)])
    assert plan.capped == []


@pytest.mark.parametrize("path", ARTICLES, ids=lambda p: p.stem)
def test_clean_keeps_body_intact(path: Path):
    """실제 기사에는 붙여넣기 오염이 없다. 필터가 본문을 깎으면 안 된다."""
    _, body = load(path)
    cleaned, dropped = clean(body)
    assert dropped == [], f"멀쩡한 본문을 버렸다: {dropped}"
    assert len(cleaned) >= len(body) * 0.98


def test_clean_removes_actual_noise():
    """복사할 때 딸려올 수 있는 것들은 걸러낸다."""
    raw = (
        "정부는 2027년부터 제도를 개편합니다.\n"
        "ⓒ 경희대학교 방송국 VOU 무단전재 및 재배포 금지\n"
        "[사진 = 교육부 제공]\n"
        "관련 기사 더 보기\n"
        "본문이 이어집니다."
    )
    cleaned, dropped = clean(raw)
    assert len(dropped) == 3
    assert "무단전재" not in cleaned
    assert "본문이 이어집니다." in cleaned


def test_article_contains_publisher_relative_date():
    """기사 작성일 기준 상대 표현이 실제로 들어 있다.

    `지난 8월 21일` — 발행일을 모르면 방송일 기준으로 다시 계산할 수 없다.
    발행일 입력이 선택이 아니라 필수인 근거다. (레퍼런스 A-1과 같은 함정)
    """
    _, body = load(FIXTURES / "vou_01_교육교부금.txt")
    assert "지난 8월 21일" in body


@pytest.mark.parametrize("path", ARTICLES, ids=lambda p: p.stem)
def test_article_has_no_forbidden_relative_outside_quotes(path: Path):
    """`어제 / 전날 / 현재` 류는 없다. 있으면 P1이 절대 날짜로 정규화해야 한다."""
    _, body = load(path)
    assert find_forbidden_relative(body) == []


def test_title_is_first_line_and_may_carry_tag():
    """제목은 첫 줄에 있다. `[보도]` 같은 접두 태그는 topic_label에서 떼야 한다."""
    t1, _ = load(FIXTURES / "vou_01_교육교부금.txt")
    t2, _ = load(FIXTURES / "vou_02_직무발명.txt")
    assert not t1.startswith("[")
    assert t2.startswith("[보도]")
