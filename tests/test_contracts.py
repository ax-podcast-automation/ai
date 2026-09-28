"""계약 — 스키마가 막아야 할 것을 실제로 막는지 확인한다."""

import pytest
from pydantic import ValidationError

from ax_podcast.contracts import BridgeParts, FactCard, Part, Turn


def test_opinion_with_quote_is_allowed():
    """직접 인용이면서 의견인 문장 — 실제 VOU 기사(교육교부금)에 나온 형태.

    type과 quote가 직교하지 않으면 이 카드를 표현할 수 없다.
    """
    card = FactCard(
        fact_id="A01.F09",
        article_ref="A01",
        type="OPINION",
        text="대학의 첨단산업 인재 양성에는 정부의 직접 재정 투자가 필요하다는 지적",
        speaker="황인성 한국사립대학총장협의회 사무총장",
        quote="대학이 AI를 비롯한 첨단산업 인재를 양성하기 위해서는 정부의 직접적인 재정 투자가 필요하다",
    )
    assert card.needs_attribution  # Q3 UNATTRIBUTED 대상
    assert card.is_quote_checkable  # Q3 QUOTE_ALTERED 대상


def test_fact_with_quote_is_allowed():
    """사실을 직접 인용으로 전한 경우 — 귀속은 불필요하지만 문자열 대조는 대상."""
    card = FactCard(
        fact_id="A02.F08",
        article_ref="A02",
        type="FACT",
        text="이번 대책이 보상과 기술 혁신의 선순환에 초점을 맞췄다고 밝혔다",
        speaker="김용선 지식재산처장",
        quote="이번 대책은 연구자의 창의적 노력이 정당한 보상으로 이어지고, 다시 산업의 기술 혁신으로 연결되는 선순환 구조를 만드는데 초점을 맞췄다",
    )
    assert not card.needs_attribution
    assert card.is_quote_checkable


def test_plain_fact_needs_neither():
    card = FactCard(
        fact_id="A01.F01",
        article_ref="A01",
        type="FACT",
        text="지방교육재정교부금의 내국세 연동 방식이 2027년부터 폐지된다",
    )
    assert not card.needs_attribution
    assert not card.is_quote_checkable


def test_opinion_card_requires_speaker():
    """귀속 없이 방송되면 방송사 판단이 된다."""
    with pytest.raises(ValidationError):
        FactCard(fact_id="A01.F04", article_ref="A01", type="OPINION", text="실효성이 부족하다")


def test_quote_requires_speaker():
    """인용문만 있고 발화자가 없으면 누구 말인지 알 수 없다."""
    with pytest.raises(ValidationError):
        FactCard(
            fact_id="A01.F02", article_ref="A01", type="FACT", text="…", quote="…라고 밝혔다"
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
