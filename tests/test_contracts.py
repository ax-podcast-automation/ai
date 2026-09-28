"""계약 — 스키마가 막아야 할 것을 실제로 막는지 확인한다."""

import pytest
from pydantic import ValidationError

from ax_podcast.contracts import BridgeParts, FactCard, Part, Turn


def test_quote_card_requires_speaker_and_quote():
    """QUOTE_ALTERED 코드 대조가 성립하려면 원문이 있어야 한다."""
    with pytest.raises(ValidationError):
        FactCard(fact_id="A01.F01", article_ref="A01", type="QUOTE", text="…")
    with pytest.raises(ValidationError):
        FactCard(
            fact_id="A01.F01", article_ref="A01", type="QUOTE", text="…", speaker="김OO 국장"
        )
    FactCard(
        fact_id="A01.F01",
        article_ref="A01",
        type="QUOTE",
        text="선제적으로 대응하겠다고 밝혔다",
        speaker="산업통상자원부 김OO 국장",
        quote="선제적으로 대응하겠습니다",
    )


def test_opinion_card_requires_speaker():
    """귀속 없이 방송되면 방송사 판단이 된다."""
    with pytest.raises(ValidationError):
        FactCard(fact_id="A01.F04", article_ref="A01", type="OPINION", text="실효성이 부족하다")


def test_fact_card_rejects_stray_quote():
    with pytest.raises(ValidationError):
        FactCard(
            fact_id="A01.F02", article_ref="A01", type="FACT", text="…", quote="…"
        )


def test_answer_leak_detected_by_code():
    """앵커가 사실을 말하는 것 자체는 위반이 아니다.
    전제로 깐 사실과 묻는 사실이 겹칠 때만 위반이다."""
    ok = Turn(
        turn_uid="A01.T001",
        speaker="ANCHOR",
        role="BRIDGE_Q",
        origin="P3",
        text="국고채 금리가 4.1%를 넘어섰다는데, 이게 얼마나 높은 수준인가요?",
        premise_fact_ids=["A01.F01"],
        asks_about=["A01.F02"],
    )
    assert not ok.leaks_answer()

    leak = ok.model_copy(update={"asks_about": ["A01.F01"]})
    assert leak.leaks_answer()


def test_bridge_headline_needs_grounding():
    """headline은 기사 사실을 담으므로 근거가 필수다."""
    q = Part(text="구체적으로 어떤 내용인가요?", origin="P3")
    with pytest.raises(ValidationError):
        BridgeParts(headline=Part(text="…", origin="P3"), question=q)
    BridgeParts(
        headline=Part(text="…", origin="P3", fact_ids=["A03.F01"]), question=q
    )


def test_bridge_parts_carry_separate_origins():
    """recap/bridge는 P4b(J2), headline/question은 P3(J1) — 검증 소관이 part마다 다르다."""
    parts = BridgeParts(
        recap=Part(text="…라는 말씀이시군요.", origin="P4b"),
        bridge=Part(text="한편 …", origin="P4b"),
        relation="shift",
        headline=Part(text="…", origin="P3", verified_by="J1", fact_ids=["A03.F01"]),
        question=Part(text="…?", origin="P3", verified_by="J1"),
    )
    assert parts.recap.verified_by is None  # 아직 J2를 안 거침
    assert parts.headline.verified_by == "J1"


def test_unverified_turns_are_j2_scope():
    from ax_podcast.contracts import EpisodeScript, Segment

    script = EpisodeScript(
        episode_id="E01",
        run_id="r_test",
        segments=[
            Segment(
                segment_id="S01",
                article_ref="A01",
                order=1,
                topic_label="요소수 확보",
                turns=[
                    Turn(
                        turn_uid="A01.T001",
                        speaker="ANCHOR",
                        role="LEAD_Q",
                        origin="P3",
                        verified_by="J1",
                        text="…",
                    ),
                    Turn(
                        turn_uid="X.BR.A01-A03",
                        speaker="ANCHOR",
                        role="BRIDGE_Q",
                        origin="P4b",
                        text="…",
                    ),
                ],
            )
        ],
    )
    assert [t.turn_uid for t in script.unverified()] == ["X.BR.A01-A03"]
