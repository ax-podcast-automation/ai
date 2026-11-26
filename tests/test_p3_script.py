"""P3 — 낭독 원고.

닫힌 세계가 처음 실전에 걸리는 단계다. P3는 원문 기사를 보지 못하고 팩트카드만 본다.

검사가 두 층이라는 것이 이 테스트의 축이다.

    하드   사실성·읽기. 폴백 사다리(L1 → L2 → L3)로 간다
    리포트 문단 길이·문단 수·자동 수정. 쌓아서 보고 프롬프트를 고친다

길이를 하드로 걸면 팩트가 적은 꼭지에서 길이를 채우려는 압력이 생기고, 그게 바로
이 파이프라인이 피하려는 실패 모드다. 그래서 길이는 리포트다.
"""

from __future__ import annotations

import json

from ax_podcast.contracts import FactCard, FactSet, Segment, Turn, Violation
from ax_podcast.providers.fake import FakeProvider
from ax_podcast.stages.p3_script import (
    HARD_CODES,
    INSTRUCTIONS,
    _speaker_present,
    apply_autofix,
    draft,
    fix_paragraphs,
    opinion_rule,
    render_cards,
    render_plan,
    verify,
)

SPEAKER = "황인성 한국사립대학총장협의회 사무총장"
QUOTE = "대학이 AI를 비롯한 첨단산업 인재를 양성하기 위해서는 정부의 직접적인 재정 투자가 필요하다"


def facts_of(*, with_opinion: bool = True) -> FactSet:
    cards = [
        FactCard(
            fact_id="A01.F01",
            article_ref="A01",
            type="FACT",
            text="지방교육재정교부금의 내국세 연동 방식이 2027년부터 폐지됩니다.",
            source_unit_ids=["A01.U001"],
        ),
        FactCard(
            fact_id="A01.F02",
            article_ref="A01",
            type="FACT",
            text="1972년 도입 이후 교부금은 내국세의 20.7%를 재원으로 배분해 왔습니다.",
            source_unit_ids=["A01.U006"],
        ),
    ]
    if with_opinion:
        cards.append(
            FactCard(
                fact_id="A01.F03",
                article_ref="A01",
                type="OPINION",
                text="대학이 첨단산업 인재를 양성하려면 정부의 직접적인 재정 투자가 필요합니다.",
                speaker=SPEAKER,
                quote=QUOTE,
                source_unit_ids=["A01.U017"],
            )
        )
    return FactSet(article_ref="A01", cards=cards)


LEAD = (
    "지방교육재정교부금의 내국세 연동 방식이 2027년부터 폐지됩니다. "
    "1972년 도입 이후 교부금은 내국세의 20.7%를 재원으로 배분해 왔습니다. "
    "학생 수가 줄어도 세수가 늘면 교부금이 함께 늘어나는 구조였습니다."
)


def segment_of(*paragraphs: tuple[str, list[str]]) -> Segment:
    turns = [
        Turn(
            turn_uid=f"A01.P{i:02d}",
            article_ref="A01",
            role="NEWS",
            origin="P3",
            text=text,
            fact_ids=ids,
        )
        for i, (text, ids) in enumerate(paragraphs, start=1)
    ]
    return Segment(segment_id="S01", article_ref="A01", order=1, topic_label="교육교부금", turns=turns)


def codes(text: str, ids: list[str] | None = None, *, facts: FactSet | None = None) -> set[str]:
    report = verify(segment_of((LEAD, ["A01.F01", "A01.F02"]), (text, ids or [])), facts or facts_of())
    return {f.code for f in report.hard}


# ── 하드 게이트 ───────────────────────────────────────────────────────


def test_clean_paragraphs_pass():
    report = verify(segment_of((LEAD, ["A01.F01", "A01.F02"])), facts_of())
    assert report.passed(), report.summary()


def test_phantom_fact_id_is_hard():
    report = verify(segment_of((LEAD, ["A01.F01"])), facts_of(), phantom=["A01.F99"])
    assert "PHANTOM_FACT_ID" in {f.code for f in report.hard}


def test_phantom_paragraph_is_hard():
    report = verify(segment_of((LEAD, ["A01.F01"])), facts_of(), phantom_paragraphs=["A01.P09"])
    assert "PHANTOM_PARAGRAPH" in {f.code for f in report.hard}


def test_empty_paragraph_is_hard():
    assert "EMPTY_TEXT" in codes("   ")


def test_hanja_is_hard():
    """TTS가 읽지 못한다. 레퍼런스 A-4 와 같은 결함이다."""
    assert "CHARSET_HANJA" in codes("當局이 개편합니다.")


def test_forbidden_relative_date_is_hard():
    """레퍼런스 A-1. 기사 작성일 기준 표현이 방송일로 넘어오면 청취자가 다른 날로 듣는다."""
    assert "FORBIDDEN_RELATIVE_DATE" in codes("전날 내국세의 20.7%를 배분했습니다.")


def test_hyeonjae_alone_does_not_trigger_a_rewrite():
    """맨 `현재` 는 날짜 기준점이 아닌 용법이 대부분이다 (D5). 실측 A04 1차 시도."""
    assert "FORBIDDEN_RELATIVE_DATE" not in codes("현재 내국세의 20.7%를 배분하고 있습니다.")


def test_unattributed_opinion_is_hard():
    """주체 없는 평가문은 방송사 판단이 된다."""
    assert "UNATTRIBUTED_OPINION" in codes("정부의 직접적인 재정 투자가 필요한 상황입니다.", ["A01.F03"])


def test_attributed_opinion_passes():
    found = codes(f"{SPEAKER}은 '{QUOTE}'고 설명했습니다.", ["A01.F03"])
    assert "UNATTRIBUTED_OPINION" not in found
    assert "QUOTE_NOT_COPIED" not in found


def test_altered_quote_is_hard():
    """인용은 복사 강제라 문자열 대조가 작동한다."""
    found = codes(f"{SPEAKER}은 '재정 투자가 절실하다고 본다'고 말했습니다.", ["A01.F03"])
    assert "QUOTE_NOT_COPIED" in found


def test_outlet_self_reference_is_hard():
    """방송하는 곳과 기사를 쓴 신문은 다른 조직이다."""
    assert "OUTLET_SELF_REFERENCE" in codes("우리신문이 묻자 정부는 그렇게 답했습니다.")


def test_our_school_is_allowed():
    """`우리학교` 는 같은 학교이므로 방송에서 쓸 수 있다."""
    assert "OUTLET_SELF_REFERENCE" not in codes("우리학교도 같은 영향을 받습니다.")


def test_name_must_be_introduced_once():
    """축약형이 풀네임보다 먼저 나오면 청취자가 맥락을 잃는다."""
    assert "NAME_NOT_INTRODUCED" in codes("양 교수는 투자를 강조했습니다.")
    assert "NAME_NOT_INTRODUCED" not in codes("양희준 교수는 강조했습니다. 양 교수는 덧붙였습니다.")


def test_findings_carry_a_span_when_locatable():
    """L2 는 span 이 든 문장을 지운다. 문장으로 짚을 수 없는 위반만 span 이 없다."""
    report = verify(
        segment_of(
            (LEAD, ["A01.F01"]),
            ("當局이 개편합니다. 전날 발표했습니다. 투자가 필요한 상황입니다.", ["A01.F03"]),
        ),
        facts_of(),
    )
    spans = {(f.code, f.span) for f in report.hard}
    assert {("CHARSET_HANJA", "當"), ("CHARSET_HANJA", "局")} <= spans
    assert ("FORBIDDEN_RELATIVE_DATE", "전날") in spans
    assert ("UNATTRIBUTED_OPINION", None) in spans


# ── 리포트 ────────────────────────────────────────────────────────────


def test_length_is_report_not_gate():
    report = verify(segment_of(("짧은 문단입니다.", ["A01.F01"])), facts_of())
    assert report.passed()
    assert "LENGTH_OUT_OF_BAND" in {f.code for f in report.soft}


def test_paragraph_count_is_report_not_gate():
    """덜어낸 문단(계획보다 적음)도, 넘친 문단도 리포트다."""
    report = verify(segment_of((LEAD, ["A01.F01"])), facts_of(), planned=2)
    assert report.passed()
    assert "PARAGRAPH_OMITTED" in {f.code for f in report.soft}
    report = verify(segment_of((LEAD, ["A01.F01"]), (LEAD, ["A01.F02"])), facts_of(), planned=1)
    assert "PARAGRAPH_COUNT" in {f.code for f in report.soft}


def test_autofix_is_applied_before_the_checks():
    """따옴표·`이날 ` 은 코드가 고친다 (§3-4). 실측 A02 1차 시도가 `이날` 하나로 재작성에 갔다."""
    segment = segment_of((LEAD + ' 그는 "투자가 필요하다"고 했습니다. 이날 행사가 열렸습니다.', []))
    fixed, findings = apply_autofix(segment)
    report = verify(fixed, facts_of())
    assert {"QUOTE_STYLE", "FORBIDDEN_RELATIVE_DATE"}.isdisjoint({f.code for f in report.hard})
    assert {f.code for f in findings} == {"AUTOFIX_QUOTE_STYLE", "AUTOFIX_INAL"}
    assert "그는 '투자가 필요하다'고 했습니다. 행사가 열렸습니다." in fixed.turns[0].text


def test_autofix_leaves_verified_paragraphs_alone():
    """판정을 받은 문자열을 고치면 판정이 무효가 된다."""
    segment = segment_of(('그는 "필요하다"고 했습니다.', []))
    segment.turns[0] = segment.turns[0].model_copy(update={"verified_by": "J1"})
    fixed, findings = apply_autofix(segment)
    assert fixed.turns[0].text == segment.turns[0].text
    assert findings == []


# ── 지시문·렌더링 ─────────────────────────────────────────────────────


def test_violations_only_carry_hard_findings():
    report = verify(segment_of(("짧은 문단입니다. 전날 발표했습니다.", ["A01.F01"])), facts_of())
    violations = report.violations()
    assert [v.turn_uid for v in violations] == ["A01.P01"]
    assert all(isinstance(v, Violation) for v in violations)
    assert violations[0].span == "전날"


def test_every_hard_code_has_an_instruction():
    """재작성 지시는 코드가 만든다. 지시 없는 하드 코드가 있으면 모델이 추측한다."""
    assert set(INSTRUCTIONS) >= HARD_CODES


def test_quote_is_shown_as_copy_target():
    cards = render_cards(facts_of())
    assert "인용(글자 그대로 복사)" in cards
    assert QUOTE in cards


def test_opinion_rule_tells_the_model_which_case_it_is():
    assert "없습니다" in opinion_rule(facts_of(with_opinion=False))
    assert SPEAKER in opinion_rule(facts_of())


def test_speaker_detection_is_not_loose():
    """`한 상황입니` 가 `한국…` 의 축약형으로 잡히면 귀속 없는 문장이 통과한다."""
    assert not _speaker_present("한국대학교육협의회 관계자", "필요한 상황입니다")
    assert _speaker_present(SPEAKER, "황 사무총장은 강조했습니다")


# ── 초안 (L0) ─────────────────────────────────────────────────────────


def plan_of(count: int = 2) -> dict:
    items = [
        {"paragraph_id": "A01.P01", "fact_ids": ["A01.F01", "A01.F02"], "focus": "폐지"},
        {"paragraph_id": "A01.P02", "fact_ids": ["A01.F03"], "focus": "의견"},
        {"paragraph_id": "A01.P03", "fact_ids": [], "focus": ""},
    ][:count]
    return {
        "article_ref": "A01",
        "paragraph_count": count,
        "paragraphs": items,
        "topic_label": "교육교부금",
        "topic_label_origin": "llm_shortened",
    }


SECOND = f"{SPEAKER}은 '{QUOTE}'고 설명했습니다. 이번 개편에 대한 대학 쪽의 요구입니다."


def response_of(*items: tuple[str, str, list[str]]) -> str:
    return json.dumps(
        {"paragraphs": [{"id": i, "text": t, "fact_ids": f} for i, t, f in items]},
        ensure_ascii=False,
    )


def run(response: str, *, count: int = 2):
    provider = FakeProvider(model="fake-p3", response=response)
    segment, report = draft(facts_of(), plan_of(count), provider)
    return segment, report, provider


def test_paragraph_ids_come_from_the_plan():
    segment, report, _ = run(
        response_of(("A01.P01", LEAD, ["A01.F01"]), ("A01.P02", SECOND, ["A01.F03"]))
    )
    assert [t.turn_uid for t in segment.turns] == ["A01.P01", "A01.P02"]
    assert report.passed(), report.summary()


def test_paragraphs_are_matched_by_id_not_position():
    """대담판 재작성은 위치로 맞추다 고친 질문을 버렸다 (설계안 §1 ②). 순서가 바뀌어도 같아야 한다."""
    forward, _, _ = run(
        response_of(("A01.P01", LEAD, ["A01.F01"]), ("A01.P02", SECOND, ["A01.F03"]))
    )
    backward, _, _ = run(
        response_of(("A01.P02", SECOND, ["A01.F03"]), ("A01.P01", LEAD, ["A01.F01"]))
    )
    assert forward == backward


def test_missing_non_lead_paragraph_is_omitted_not_failed():
    """맥락 없이 떠 있는 카드는 빼라고 한다 (듣는 흐름). 리드가 아니면 문단째 덜어낸다."""
    segment, report, _ = run(response_of(("A01.P01", LEAD, ["A01.F01"])))
    assert [t.turn_uid for t in segment.turns] == ["A01.P01"]
    assert report.passed(), report.summary()
    assert "PARAGRAPH_OMITTED" in {f.code for f in report.soft}


def test_missing_lead_is_empty_text():
    """리드 없는 꼭지는 없다 — 사다리로 간다."""
    segment, report, _ = run(response_of(("A01.P02", SECOND, ["A01.F03"])))
    assert segment.turns[0].text == ""
    assert ("EMPTY_TEXT", "A01.P01") in {(f.code, f.turn_uid) for f in report.hard}


def test_unknown_paragraph_id_is_phantom():
    segment, report, _ = run(
        response_of(
            ("A01.P01", LEAD, ["A01.F01"]),
            ("A01.P02", SECOND, ["A01.F03"]),
            ("A01.P09", "계획에 없는 문단입니다.", []),
        )
    )
    assert "PHANTOM_PARAGRAPH" in {f.code for f in report.hard}
    assert [t.turn_uid for t in segment.turns] == ["A01.P01", "A01.P02"]


def test_phantom_fact_id_in_a_response_is_hard():
    _, report, _ = run(
        response_of(("A01.P01", LEAD, ["A01.F01", "A01.F99"]), ("A01.P02", SECOND, ["A01.F03"]))
    )
    assert "PHANTOM_FACT_ID" in {f.code for f in report.hard}


def test_unparseable_response_raises_for_the_ladder():
    """파싱 실패는 예외로 올라간다 — 사다리가 받아서 L3 로 보낸다 (계획 P6)."""
    import pytest

    with pytest.raises(ValueError):
        run("이건 JSON 이 아닙니다")


def test_origin_is_p3_so_j1_knows_its_scope():
    segment, _, _ = run(
        response_of(("A01.P01", LEAD, ["A01.F01"]), ("A01.P02", SECOND, ["A01.F03"]))
    )
    assert {(t.origin, t.verified_by, t.role, t.speaker) for t in segment.turns} == {
        ("P3", None, "NEWS", "ANNOUNCER")
    }


def test_prompt_does_not_contain_the_article_body():
    """원문을 주면 세상 지식으로 카드 밖을 채우고, 그 경로는 검증되지 않는다."""
    _, _, provider = run(response_of(("A01.P01", LEAD, ["A01.F01"])))
    whole = provider.calls[0].prompt + (provider.calls[0].cache_prefix or "")
    assert "A01.U001" not in whole


def test_cards_are_the_cache_prefix():
    """문단 재작성(L1)이 같은 블록을 다시 보낸다. 프리픽스여야 캐시가 걸린다."""
    _, _, provider = run(response_of(("A01.P01", LEAD, ["A01.F01"])))
    assert provider.calls[0].cache_prefix == render_cards(facts_of())


def test_plan_marks_the_lead_paragraph():
    plan = render_plan(plan_of(2))
    assert "A01.P01 (리드)" in plan
    assert "A01.P02 (리드)" not in plan


def test_report_records_model_and_prompt_version():
    _, report, _ = run(response_of(("A01.P01", LEAD, ["A01.F01"])))
    assert report.model == "fake-p3"
    assert report.prompt_digest


# ── 문단 재작성 (L1) — §1 ② 의 교훈 ─────────────────────────────────


def three_paragraphs(*, verified: bool = True) -> Segment:
    seg = segment_of((LEAD, ["A01.F01"]), ("전날 발표했습니다. 둘째 문단입니다.", ["A01.F02"]), (SECOND, ["A01.F03"]))
    mark = "J1" if verified else None
    seg.turns = [t.model_copy(update={"verified_by": mark}) for t in seg.turns]
    seg.turns[1] = seg.turns[1].model_copy(update={"verified_by": None})
    return seg


FLAG = [Violation(turn_uid="A01.P02", question_id="Q1", span="전날", instruction="날짜를 쓰십시오.")]


def fix(segment: Segment, response: str, violations=FLAG):
    provider = FakeProvider(model="fake-fix", response=response)
    fixed, report = fix_paragraphs(facts_of(), plan_of(3), segment, violations, provider)
    return fixed, report, provider


def test_echoing_the_flagged_paragraph_changes_nothing():
    """직전 문단을 그대로 돌려주면 꼭지가 그대로여야 한다 — round-trip."""
    seg = three_paragraphs(verified=False)
    p02 = seg.turns[1]
    fixed, _, _ = fix(seg, response_of(("A01.P02", p02.text, p02.fact_ids)))
    assert fixed == seg


def test_unflagged_paragraphs_are_byte_identical_after_a_fix():
    seg = three_paragraphs()
    fixed, report, _ = fix(seg, response_of(("A01.P02", "둘째 문단입니다.", ["A01.F02"])))
    assert fixed.turns[0] == seg.turns[0]
    assert fixed.turns[2] == seg.turns[2]
    assert fixed.turns[1].text == "둘째 문단입니다."
    assert report.passed(), report.summary()


def test_only_changed_paragraphs_lose_their_verification():
    """통과한 문단은 J1 표시가 남아 다시 판정되지 않는다 (j1.targets)."""
    fixed, _, _ = fix(three_paragraphs(), response_of(("A01.P02", "둘째 문단입니다.", ["A01.F02"])))
    assert [t.verified_by for t in fixed.turns] == ["J1", None, "J1"]


def test_fix_response_for_an_unflagged_id_is_ignored():
    """지적받지 않은 문단을 응답에 넣어도 코드가 버린다."""
    seg = three_paragraphs()
    fixed, _, _ = fix(
        seg,
        response_of(("A01.P01", "바꿔치기한 리드입니다.", []), ("A01.P02", "둘째 문단입니다.", [])),
    )
    assert fixed.turns[0] == seg.turns[0]


def test_unknown_id_in_a_fix_response_is_ignored():
    seg = three_paragraphs()
    fixed, _, _ = fix(
        seg, response_of(("A01.P09", "없는 문단입니다.", []), ("A01.P02", "둘째 문단입니다.", []))
    )
    assert [t.turn_uid for t in fixed.turns] == ["A01.P01", "A01.P02", "A01.P03"]


def test_missing_flagged_paragraph_stays_as_it_was():
    """응답에 지적된 id 가 없으면 고쳐지지 않은 채로 남는다 — 다시 걸려서 다음 칸으로 간다."""
    seg = three_paragraphs()
    fixed, report, _ = fix(seg, response_of())
    assert fixed == seg
    assert "FORBIDDEN_RELATIVE_DATE" in {f.code for f in report.hard}


def test_fix_prompt_shows_neighbours_as_read_only():
    _, _, provider = fix(three_paragraphs(), response_of())
    prompt = provider.calls[0].prompt
    assert "[고칠 문단 A01.P02] 카드: A01.F03" in prompt  # 계획의 카드
    assert "[읽기만 할 문단 A01.P01]" in prompt
    assert "[읽기만 할 문단 A01.P03]" in prompt
    assert "- 전날" in prompt
    assert "→ 날짜를 쓰십시오." in prompt


def test_fix_uses_the_same_cache_prefix_as_the_draft():
    _, _, provider = fix(three_paragraphs(), response_of())
    assert provider.calls[0].cache_prefix == render_cards(facts_of())


def test_absolute_dates_in_a_draft_are_spoken_from_the_broadcast_date():
    """카드가 방송일 기준인데도 모델이 절대 날짜를 쓰면, 고치는 방법이 하나뿐이라 코드가 고친다."""
    from datetime import date

    segment = segment_of(("경희대는 2026년 11월 4일 열린 경기에서 이겼습니다.", []))
    fixed, findings = apply_autofix(segment, broadcast=date(2026, 11, 26))
    assert fixed.turns[0].text == "경희대는 지난 4일 열린 경기에서 이겼습니다."
    assert {f.code for f in findings} == {"AUTOFIX_BROADCAST_DATE"}


def test_cards_shown_to_p3_carry_no_iso_dates():
    """ISO 날짜를 따로 보여주면 모델이 `2026년 11월 4일` 을 다시 쓴다."""
    from datetime import date

    facts = facts_of()
    facts.cards[0] = facts.cards[0].model_copy(update={"absolute_dates": [date(2026, 11, 4)]})
    assert "2026-11-04" not in render_cards(facts)


def test_fix_that_empties_a_non_lead_paragraph_drops_it():
    """"빼는 것이 첫 번째 방법" — 지적된 문단을 비워 돌려주면 리드가 아닌 한 문단째 뺀다."""
    seg = three_paragraphs()
    fixed, report, _ = fix(seg, response_of(("A01.P02", "", [])))
    assert [t.turn_uid for t in fixed.turns] == ["A01.P01", "A01.P03"]
    assert report.passed(), report.summary()
