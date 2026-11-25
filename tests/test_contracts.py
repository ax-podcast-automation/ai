"""계약 — 스키마가 막아야 할 것을 실제로 막는지 확인한다."""

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from ax_podcast.contracts import EpisodeScript, FactCard, Segment, Turn


def test_opinion_with_quote_is_allowed():
    """직접 인용이면서 의견인 문장 — 실제 기사(교육교부금)에 나온 형태.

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


def _news(uid: str, *, verified_by=None, origin="P3") -> Turn:
    return Turn(turn_uid=uid, article_ref="A01", role="NEWS", origin=origin,
                verified_by=verified_by, text="…")


def test_turn_roles_are_monologue_only():
    """대담 역할·화자는 계약에서 빠졌다 (태그 dialogue-v1)."""
    with pytest.raises(ValidationError):
        Turn(turn_uid="A01.T001", role="ANSWER", origin="P3", text="…")
    with pytest.raises(ValidationError):
        Turn(turn_uid="A01.T001", speaker="ANCHOR", role="NEWS", origin="P3", text="…")
    assert _news("A01.P01").speaker == "ANNOUNCER"


def test_segment_level_defaults_to_l0():
    seg = Segment(segment_id="S01", article_ref="A01", order=1, topic_label="요소수 확보")
    assert seg.level == "L0"
    with pytest.raises(ValidationError):
        Segment(segment_id="S01", article_ref="A01", order=1, topic_label="…", level="L4")


def test_excerpt_paragraph_is_p0_verified_by_code():
    """L3 원문 발췌의 표시 — 원문 대조는 코드가 했다."""
    turn = Turn(turn_uid="A01.P01", role="NEWS", origin="P0", verified_by="code",
                text="…", source_unit_ids=["A01.U001", "A01.U003"])
    assert turn.source_unit_ids == ["A01.U001", "A01.U003"]


def test_unverified_turns_are_reported():
    """조립이 끝난 대본에 미검증 문단이 남으면 안 된다. 그것을 찾는 수단이다."""
    script = EpisodeScript(
        episode_id="E01",
        run_id="r_test",
        segments=[
            Segment(
                segment_id="S01",
                article_ref="A01",
                order=1,
                topic_label="요소수 확보",
                turns=[_news("A01.P01", verified_by="J1"), _news("A01.P02")],
            )
        ],
    )
    assert [t.turn_uid for t in script.unverified()] == ["A01.P02"]
    assert [t.turn_uid for t in script.segments[0].paragraphs] == ["A01.P01", "A01.P02"]


def test_schemas_match_the_contracts():
    """커밋된 schemas/ 가 계약에서 생성한 것과 같아야 한다 — backend/frontend 가 소비한다."""
    from ax_podcast import contracts

    root = Path(__file__).resolve().parents[1] / "schemas"
    models = {
        "manifest": contracts.Manifest,
        "article": contracts.Article,
        "fact_set": contracts.FactSet,
        "episode_script": contracts.EpisodeScript,
        "article_verdict": contracts.ArticleVerdict,
        "run_meta": contracts.RunMeta,
    }
    for name, model in models.items():
        committed = json.loads((root / f"{name}.schema.json").read_text(encoding="utf-8"))
        assert committed == model.model_json_schema(), f"{name} — `python -m ax_podcast schema`"
