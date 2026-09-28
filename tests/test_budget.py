"""길이 예산 — 이번 설계 결정(7~10분)이 실제로 성립하는지 확인한다."""

from ax_podcast.text import budget


def test_pairs_scale_with_facts():
    """팩트가 적으면 쌍 수가 줄고, 많아도 4쌍에서 멈춘다."""
    assert budget.pairs_for_facts(0) == 2
    assert budget.pairs_for_facts(3) == 2
    assert budget.pairs_for_facts(6) == 3
    assert budget.pairs_for_facts(8) == 4
    assert budget.pairs_for_facts(30) == 4


def test_segment_chars_matches_reference():
    """레퍼런스 꼭지 길이 분포(P10 757 / P50 969 / P90 1276)와 같은 구간에 든다."""
    assert 600 <= budget.segment_chars(2) <= 700
    assert 800 <= budget.segment_chars(3) <= 950
    assert 1050 <= budget.segment_chars(4) <= 1200


def test_four_articles_three_pairs_lands_in_target():
    """4자료 x Q&A 3쌍이 7~10분 창에 들어간다 — 7~10분을 고른 근거."""
    plan = budget.plan_episode([(f"A{i:02d}", 6) for i in range(1, 5)])
    assert all(s.pairs == 3 for s in plan.segments)
    assert plan.in_target
    assert 480 <= plan.seconds <= 560


def test_six_thin_articles_also_in_target():
    """자료가 많고 얇아도 창에 들어간다."""
    plan = budget.plan_episode([(f"A{i:02d}", 3) for i in range(1, 7)])
    assert all(s.pairs == 2 for s in plan.segments)
    assert plan.in_target


def test_thin_episode_advises_more_sources():
    """자료가 부족하면 막지 않고 알려만 준다."""
    plan = budget.plan_episode([("A01", 2), ("A02", 2)])
    assert not plan.in_target
    assert "자료를 더" in (plan.advice() or "")


def test_lead_segment_is_longer():
    """첫 꼭지는 LEAD_Q가 BRIDGE_Q보다 길다."""
    assert budget.segment_chars(3, is_lead=True) > budget.segment_chars(3)
