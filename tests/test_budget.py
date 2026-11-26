"""길이 예산 — 방송국 요구(2~3분, 기사 2~4건)가 실제로 성립하는지 확인한다."""

import pytest

from ax_podcast.text import budget


def test_paragraphs_scale_with_facts():
    """팩트가 적으면 문단이 줄고, 많아도 3문단에서 멈춘다."""
    assert budget.paragraphs_for_facts(0) == 1
    assert budget.paragraphs_for_facts(2) == 1
    assert budget.paragraphs_for_facts(4) == 2
    assert budget.paragraphs_for_facts(6) == 3
    assert budget.paragraphs_for_facts(30) == 3


def test_three_articles_get_two_paragraphs():
    """설계안 §2-5 — 3건이면 기사당 약 58초, 2문단."""
    assert budget.max_paragraphs_for_episode(3) == 2


def test_five_articles_get_one_paragraph():
    """5건이면 기사당 약 35초, 1문단. 줄이는 건 누락이라 안전하다 — 기사를 버리지 않는다."""
    assert budget.max_paragraphs_for_episode(5) == 1


def test_three_article_episode_lands_in_150_to_210_seconds():
    plan = budget.plan_episode([(f"A{i:02d}", 6) for i in range(1, 4)])
    assert all(s.paragraphs == 2 for s in plan.segments)
    assert plan.in_target, plan.human_duration()


def test_vou_demo_length_is_reproduced():
    """수기 데모(3건 × 2문단, 1,457자)가 실제로 약 3분 30초였다. 예산이 그 근처를 낸다."""
    plan = budget.plan_episode([(f"A{i:02d}", 6) for i in range(1, 4)])
    demo_seconds = budget.seconds_for_chars(1457)
    assert plan.seconds == pytest.approx(demo_seconds, rel=0.10)


def test_template_chars_follow_the_config():
    """오프닝·클로징은 방송국 문구 길이로 잰다. 길어지면 기사 몫이 준다."""
    assert budget.max_paragraphs_for_episode(3, template_chars=600) == 1
    plan = budget.plan_episode([("A01", 4)], template_chars=300)
    assert plan.chars == 300 + plan.segments[0].chars


def test_single_article_has_no_transition():
    """기사가 1건이면 전환 멘트가 없다 (§2-2)."""
    plan = budget.plan_episode([("A01", 4)])
    assert plan.segments[0].chars == budget.segment_chars(2, with_transition=False)


def test_thin_episode_advises_more_sources():
    """자료가 부족하면 막지 않고 알려만 준다."""
    plan = budget.plan_episode([("A01", 2), ("A02", 2)])
    assert not plan.in_target
    assert "자료를 더" in (plan.advice() or "")


def test_excerpt_budget_excludes_the_transition():
    """L3 발췌는 문단 글자만 센다. 전환 멘트는 P4 가 붙인다."""
    assert budget.chars_for_segment(2) == 2 * budget.PARAGRAPH_CHARS
