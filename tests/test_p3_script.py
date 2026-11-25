"""P3 — 대본 생성.

닫힌 세계가 처음 실전에 걸리는 단계다. P3는 원문 기사를 보지 못하고 팩트카드만 본다.

검사가 두 층이라는 것이 이 테스트의 축이다.

    하드   사실성·구조. 재작성 루프를 돈다
    리포트 참고 레퍼런스 측정치에서 벗어난 것. 쌓아서 보고 프롬프트를 고친다

길이를 하드로 걸면 팩트가 적은 꼭지에서 길이를 채우려는 압력이 생기고, 그게 바로
이 파이프라인이 피하려는 실패 모드다. 그래서 길이는 리포트다.
"""

from __future__ import annotations

import json

import pytest

from ax_podcast.contracts import FactCard, FactSet, Violation
from ax_podcast.providers.fake import FakeProvider
from ax_podcast.stages.p3_script import (
    ASSEMBLED_CHAR_BANDS,
    HARD_CODES,
    TURN_CHAR_BANDS,
    _speaker_present,
    draft,
    drop_unanswerable_pairs,
    opinion_rule,
    question_kind,
    render_cards,
    rewrite,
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


def plan_of(pairs: int = 2) -> dict:
    beats = [
        {"beat_id": "B01", "fact_ids": ["A01.F01"], "asks_about": ["A01.F01"], "focus": "폐지"},
        {"beat_id": "B02", "fact_ids": ["A01.F02"], "asks_about": ["A01.F02"], "focus": "배경"},
        {"beat_id": "B03", "fact_ids": ["A01.F03"], "asks_about": ["A01.F03"], "focus": "의견"},
    ][:pairs]
    return {
        "article_ref": "A01",
        "pairs": pairs,
        "topic_label": "교육교부금",
        "topic_label_origin": "llm_shortened",
        "intro": {"fact_ids": ["A01.F01"], "focus": "폐지"},
        "beats": beats,
    }


LONG_ANSWER = (
    "1972년 도입 이후 교부금은 내국세의 20.7%를 재원으로 배분해 왔습니다. "
    "학생 수가 줄어도 세수가 늘면 교부금이 함께 늘어나는 구조였습니다. "
    "정부는 2027년부터 이 연동 방식을 폐지하기로 했습니다. "
    "개편 필요성이 꾸준히 제기돼 왔다는 설명입니다. 재원은 고등교육에 쓰입니다."
)


def payload(**over) -> dict:
    base = {
        "headline": {
            "text": "지방교육재정교부금의 내국세 연동 방식이 2027년부터 폐지됩니다. 55년 만의 개편입니다.",
            "fact_ids": ["A01.F01"],
        },
        "question": {"text": "지금까지는 어떤 방식으로 배분해 왔습니까?", "premise_fact_ids": []},
        "pairs": [
            {
                "beat_id": "B01",
                "answer": {"text": LONG_ANSWER, "fact_ids": ["A01.F01"]},
                "followup": None,
            },
            {
                "beat_id": "B02",
                "answer": {"text": LONG_ANSWER, "fact_ids": ["A01.F02"]},
                "followup": {
                    "text": "그렇다면 개편 이후에는 어떤 기준이 적용됩니까?",
                    "premise_fact_ids": [],
                },
            },
        ],
    }
    base.update(over)
    return base


def run(data: dict, *, facts: FactSet | None = None, pairs: int = 2, is_lead: bool = False):
    facts = facts or facts_of()
    provider = FakeProvider(model="fake-p3", response=json.dumps(data, ensure_ascii=False))
    segment, report = draft(facts, plan_of(pairs), provider, is_lead=is_lead)
    return segment, report, provider


# ── 구조 ──────────────────────────────────────────────────────────────


def test_turns_alternate_and_pair_count_matches_budget():
    segment, report, _ = run(payload())
    assert [t.role for t in segment.turns] == ["BRIDGE_Q", "ANSWER", "FOLLOWUP_Q", "ANSWER"]
    assert [t.speaker for t in segment.turns] == ["ANCHOR", "REPORTER", "ANCHOR", "REPORTER"]
    assert segment.qa_pairs == 2
    assert report.passed(), report.summary()


def test_first_segment_is_lead_q():
    """첫 꼭지에는 이전 꼭지가 없다. recap/bridge 자리가 비어 있어야 한다."""
    segment, _, _ = run(payload(), is_lead=True)
    intro = segment.turns[0]
    assert intro.role == "LEAD_Q"
    assert intro.parts.recap is None and intro.parts.bridge is None
    assert intro.parts.headline.fact_ids == ["A01.F01"]


def test_turn_uids_are_positional_and_stable():
    """재생성해도 바뀌지 않아야 재시도 이력과 사람 라벨이 어긋나지 않는다."""
    first, _, _ = run(payload())
    second, _, _ = run(payload())
    assert [t.turn_uid for t in first.turns] == [t.turn_uid for t in second.turns]
    assert first.turns[0].turn_uid == "A01.T001"


def test_headline_always_has_fact_ids():
    """계약상 필수다. 비면 P2b의 인트로 선언으로 채운다 — 그래서 intro_strict 를 켤 수 있다."""
    segment, _, _ = run(payload(headline={"text": "개편됩니다.", "fact_ids": []}))
    assert segment.turns[0].parts.headline.fact_ids == ["A01.F01"]


def test_pair_count_mismatch_is_hard():
    data = payload()
    data["pairs"] = data["pairs"][:1]
    _, report, _ = run(data)
    assert "PAIR_COUNT" in {f.code for f in report.hard}


def test_origin_is_p3_so_j1_knows_its_scope():
    """origin/verified_by 가 검증 소관 전체를 정의한다 (architecture.md 3장)."""
    segment, _, _ = run(payload())
    assert all(t.origin == "P3" for t in segment.turns)
    assert all(t.verified_by is None for t in segment.turns)


# ── 닫힌 세계 ─────────────────────────────────────────────────────────


def test_prompt_does_not_contain_the_article_body():
    """원문을 주면 세상 지식으로 카드 밖 내용을 채우고, 그 경로는 검증되지 않는다."""
    _, _, provider = run(payload())
    prompt = provider.calls[0].prompt
    assert "A01.F01" in prompt
    # 카드 text 는 들어가지만 원문 문장(U-id)은 들어가지 않는다.
    assert "A01.U001" not in prompt
    assert "U006" not in prompt


def test_cards_are_the_cache_prefix():
    """재작성 때 같은 카드 블록을 다시 보낸다. 턴 수만큼 토큰이 곱해지지 않게 한다."""
    _, _, provider = run(payload())
    assert provider.calls[0].cache_prefix
    assert "A01.F01" in provider.calls[0].cache_prefix


def test_phantom_fact_id_is_hard():
    data = payload()
    data["pairs"][0]["answer"]["fact_ids"] = ["A01.F01", "A01.F99"]
    _, report, _ = run(data)
    assert "PHANTOM_FACT_ID" in {f.code for f in report.hard}


def test_quote_is_shown_as_copy_target():
    cards = render_cards(facts_of())
    assert "인용(글자 그대로 복사)" in cards
    assert QUOTE in cards


# ── 하드 게이트 ───────────────────────────────────────────────────────


def test_hanja_is_hard():
    """TTS가 읽지 못한다. 레퍼런스 A-4 와 같은 결함이다."""
    _, report, _ = run(payload(headline={"text": "當局이 개편합니다.", "fact_ids": ["A01.F01"]}))
    assert "CHARSET_HANJA" in {f.code for f in report.hard}


def test_double_quote_is_fixed_not_rewritten():
    """작은따옴표로 통일한다. 답이 하나뿐이라 재작성이 아니라 코드가 고친다 (§3-4)."""
    data = payload()
    data["pairs"][0]["answer"]["text"] = '그는 "투자가 필요하다"고 말했습니다.'
    segment, report, _ = run(data)
    assert "QUOTE_STYLE" not in {f.code for f in report.hard}
    assert "AUTOFIX_QUOTE_STYLE" in {f.code for f in report.soft}
    assert segment.turns[1].text == "그는 '투자가 필요하다'고 말했습니다."


def test_forbidden_relative_date_is_hard():
    """레퍼런스 A-1. 기사 작성일 기준 표현이 방송일로 넘어오면 청취자가 다른 날로 듣는다."""
    data = payload()
    data["pairs"][0]["answer"]["text"] = "전날 내국세의 20.7%를 배분했습니다. " + LONG_ANSWER
    _, report, _ = run(data)
    assert "FORBIDDEN_RELATIVE_DATE" in {f.code for f in report.hard}


def test_inal_is_fixed_before_the_checks():
    """`이날 ` 은 지워도 사실이 늘지 않는다. 실측 A02 1차 시도가 이것 하나로 재작성에 갔다."""
    data = payload()
    data["pairs"][1]["followup"]["text"] = "그렇다면 이날 행사는 어떤 순서로 진행됐습니까?"
    segment, report, _ = run(data)
    assert "FORBIDDEN_RELATIVE_DATE" not in {f.code for f in report.hard}
    assert "AUTOFIX_INAL" in {f.code for f in report.soft}
    assert "그렇다면 행사는 어떤 순서로 진행됐습니까?" in [t.text for t in segment.turns]


def test_hyeonjae_alone_does_not_trigger_a_rewrite():
    """맨 `현재` 는 날짜 기준점이 아닌 용법이 대부분이다 (D5). 실측 A04 1차 시도."""
    data = payload()
    data["pairs"][0]["answer"]["text"] = "현재 내국세의 20.7%를 배분하고 있습니다. " + LONG_ANSWER
    _, report, _ = run(data)
    assert "FORBIDDEN_RELATIVE_DATE" not in {f.code for f in report.hard}


def test_answer_leak_is_hard():
    """앵커가 사실을 말하는 것 자체는 위반이 아니다. 묻는 사실을 미리 말할 때만이다."""
    _, report, _ = run(
        payload(
            question={
                "text": "내국세의 20.7%를 배분해 왔는데, 지금까지 어떤 방식이었습니까?",
                "premise_fact_ids": ["A01.F01"],
            }
        )
    )
    assert "ANSWER_LEAK" in {f.code for f in report.hard}


def test_anchor_may_state_facts_it_does_not_ask_about():
    """레퍼런스 앵커 질문의 26%가 숫자를 담는다. 전제 자체를 막으면 그 스타일이 불가능하다."""
    _, report, _ = run(
        payload(
            question={
                "text": "2027년부터 폐지된다고 하는데, 지금까지는 어떤 방식이었습니까?",
                "premise_fact_ids": ["A01.F02"],
            }
        )
    )
    assert "ANSWER_LEAK" not in {f.code for f in report.hard}


def test_unattributed_opinion_is_hard():
    """주체 없는 평가문은 방송사 판단이 된다."""
    data = payload()
    data["pairs"][1]["answer"] = {
        "text": "정부의 직접적인 재정 투자가 필요한 상황입니다. " + LONG_ANSWER,
        "fact_ids": ["A01.F03"],
    }
    _, report, _ = run(data)
    assert "UNATTRIBUTED_OPINION" in {f.code for f in report.hard}


def test_attributed_opinion_passes():
    data = payload()
    data["pairs"][1]["answer"] = {
        "text": f"{SPEAKER}은 '{QUOTE}'고 설명했습니다. 투자 확대가 필요하다는 취지입니다. "
        "교육 환경 개선에 쓰일 예정입니다.",
        "fact_ids": ["A01.F03"],
    }
    _, report, _ = run(data)
    assert "UNATTRIBUTED_OPINION" not in {f.code for f in report.hard}
    assert "QUOTE_NOT_COPIED" not in {f.code for f in report.hard}


def test_altered_quote_is_hard():
    """인용은 복사 강제라 문자열 대조가 작동한다."""
    data = payload()
    data["pairs"][1]["answer"] = {
        "text": f"{SPEAKER}은 '재정 투자가 절실하다고 본다'고 말했습니다. " + LONG_ANSWER,
        "fact_ids": ["A01.F03"],
    }
    _, report, _ = run(data)
    assert "QUOTE_NOT_COPIED" in {f.code for f in report.hard}


def test_outlet_self_reference_is_hard():
    """방송하는 곳과 기사를 쓴 신문은 다른 조직이다."""
    data = payload()
    data["pairs"][0]["answer"]["text"] = "우리신문이 묻자 정부는 그렇게 답했습니다. " + LONG_ANSWER
    _, report, _ = run(data)
    assert "OUTLET_SELF_REFERENCE" in {f.code for f in report.hard}


def test_our_school_is_allowed():
    """`우리학교` 는 같은 학교이므로 방송에서 쓸 수 있다."""
    data = payload()
    data["pairs"][0]["answer"]["text"] = "우리학교도 같은 영향을 받습니다. " + LONG_ANSWER
    _, report, _ = run(data)
    assert "OUTLET_SELF_REFERENCE" not in {f.code for f in report.hard}


def test_reaction_question_without_opinion_card_is_hard():
    """교내 기사에는 반론·전문가 평가가 거의 없다 (C-6).

    의견 카드가 없으면 리포터가 답할 근거가 없고, 답하면 지어낸 것이 된다.
    """
    facts = facts_of(with_opinion=False)
    data = payload()
    data["pairs"][1]["followup"] = {"text": "재계 반응은 어떻습니까?", "premise_fact_ids": []}
    _, report, _ = run(data, facts=facts)
    assert "QUESTION_WITHOUT_OPINION" in {f.code for f in report.hard}


def test_reaction_question_is_fine_when_an_opinion_exists():
    data = payload()
    data["pairs"][1]["followup"] = {"text": "대학 쪽 반응은 어떻습니까?", "premise_fact_ids": []}
    _, report, _ = run(data)
    assert "QUESTION_WITHOUT_OPINION" not in {f.code for f in report.hard}


def test_opinion_rule_tells_the_model_which_case_it_is():
    """추상적으로 적으면 모델이 판단해야 한다. 유무를 코드가 알려주면 판단할 일이 없다."""
    assert "없습니다" in opinion_rule(facts_of(with_opinion=False))
    assert SPEAKER in opinion_rule(facts_of())


# ── 못 쓰는 쌍 덜어내기 ───────────────────────────────────────────────


def _blank_followups(segment):
    """모델이 물을 거리가 없어 질문을 비워버린 상태를 만든다 — 실측 A03이 그랬다."""
    turns = [
        t.model_copy(update={"text": "", "parts": None}) if t.role == "FOLLOWUP_Q" else t
        for t in segment.turns
    ]
    return segment.model_copy(update={"turns": turns})


def test_empty_followup_is_removed_with_its_answer():
    """질문만 빼면 답변이 허공에 뜬다. 쌍으로 뺀다."""
    segment, _, _ = run(payload())
    trimmed, outline, removed = drop_unanswerable_pairs(_blank_followups(segment), plan_of(2))

    roles = [t.role for t in trimmed.turns]
    assert "FOLLOWUP_Q" not in roles
    assert len(removed) == 2, removed
    assert roles[0] in {"LEAD_Q", "BRIDGE_Q"}, "꼭지 입구는 남는다"
    assert outline["pairs"] == len(outline["beats"]) == 1, "예산도 같이 줄어야 한다"


def test_nothing_is_removed_when_every_question_has_text():
    segment, _, _ = run(payload())
    outline = plan_of(2)
    trimmed, kept_outline, removed = drop_unanswerable_pairs(segment, outline)
    assert removed == []
    assert trimmed is segment, "손댈 것이 없으면 원본 그대로다"
    assert kept_outline is outline


def test_the_opening_question_is_never_removed():
    """도입이 없으면 꼭지가 성립하지 않는다. 비어 있다면 그건 다른 문제다."""
    segment, _, _ = run(payload())
    turns = [
        t.model_copy(update={"text": "", "parts": None}) if t.role in {"LEAD_Q", "BRIDGE_Q"} else t
        for t in segment.turns
    ]
    _, _, removed = drop_unanswerable_pairs(segment.model_copy(update={"turns": turns}), plan_of(2))
    assert removed == []


def test_trimmed_segment_passes_the_code_gate():
    """덜어낸 결과가 다시 걸리면 살린 의미가 없다."""
    facts = facts_of()
    segment, _, _ = run(payload(), facts=facts)
    blanked = _blank_followups(segment)
    assert not verify(blanked, facts, plan_of(2)).passed()

    trimmed, outline, removed = drop_unanswerable_pairs(blanked, plan_of(2))
    assert removed
    assert verify(trimmed, facts, outline).passed(), "덜어낸 결과가 또 걸리면 살린 의미가 없다"


# ── 리포트 층 ─────────────────────────────────────────────────────────


def test_length_is_report_not_gate():
    """길이를 하드로 걸면 팩트가 적은 꼭지에서 채우려는 압력이 생긴다."""
    assert "LENGTH_OUT_OF_BAND" not in HARD_CODES
    data = payload()
    data["pairs"][0]["answer"]["text"] = "짧습니다."
    _, report, _ = run(data)
    assert "LENGTH_OUT_OF_BAND" in {f.code for f in report.soft}
    assert report.passed(), "리포트 항목으로 재작성을 돌리지 않는다"


def test_intro_band_excludes_parts_p4b_adds_later():
    """레퍼런스 밴드는 4파트가 모두 붙은 턴의 측정치다. P3 시점엔 둘뿐이다."""
    assert TURN_CHAR_BANDS["BRIDGE_Q"][1] < ASSEMBLED_CHAR_BANDS["BRIDGE_Q"][1]
    _, report, _ = run(payload())
    intro_uid = "A01.T001"
    assert not [
        f for f in report.soft if f.code == "LENGTH_OUT_OF_BAND" and f.turn_uid == intro_uid
    ]


def test_affirmative_opener_ratio_is_reported():
    """매번 `네`로 시작하면 기계처럼 들린다. 레퍼런스는 36%다."""
    data = payload()
    for pair in data["pairs"]:
        pair["answer"]["text"] = "네, " + LONG_ANSWER
    _, report, _ = run(data)
    assert report.affirmative_ratio == 1.0
    assert "AFFIRMATIVE_OPENER_RATIO" in {f.code for f in report.soft}
    assert report.passed()


def test_repeated_question_kind_is_reported():
    data = payload(question={"text": "얼마나 큰 규모입니까?", "premise_fact_ids": []})
    data["pairs"][1]["followup"] = {"text": "그렇다면 얼마나 늘어납니까?", "premise_fact_ids": []}
    _, report, _ = run(data)
    assert "규모" in report.repeated_question_kinds
    assert report.passed()


def test_too_many_reactions_is_reported():
    data = payload(question={"text": "심각하네요. 지금까지는 어땠습니까?", "premise_fact_ids": []})
    data["pairs"][1]["followup"] = {
        "text": "고무적인데요. 그렇다면 다음 단계는 무엇입니까?",
        "premise_fact_ids": [],
    }
    _, report, _ = run(data)
    assert report.reaction_count == 2
    assert "TOO_MANY_REACTIONS" in {f.code for f in report.soft}


@pytest.mark.parametrize(
    ("text", "kind"),
    [
        ("얼마나 높은 수준인가요?", "규모"),
        ("그 배경은 무엇입니까?", "배경"),
        ("구체적으로 어떤 내용입니까?", "내용"),
        ("재계 반응은 어떻습니까?", "반응"),
        ("향후 전망은 어떻습니까?", "전망"),
        ("그렇군요.", None),
    ],
)
def test_question_kind_classification(text: str, kind: str | None):
    assert question_kind(text) == kind


# ── 발화자 탐지 ───────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("text", "present"),
    [
        ("정부의 직접적인 재정 투자가 필요한 상황입니다.", False),
        ("황 사무총장은 투자가 필요하다고 설명했습니다.", True),
        ("황인성 사무총장은 그렇게 말했습니다.", True),
        ("한국사립대학총장협의회는 그렇게 밝혔습니다.", True),
    ],
)
def test_speaker_detection_is_not_loose(text: str, present: bool):
    """`성 + 아무 한글`로 잡으면 `필요한 상황입니다` 가 축약형으로 통과한다."""
    assert _speaker_present(SPEAKER, text) is present


# ── 재작성 ────────────────────────────────────────────────────────────


def test_rewrite_regenerates_the_whole_segment():
    """턴 하나만 고치면 앵커 질문과 리포터 답변의 짝이 깨진다."""
    segment, report, _ = run(payload(headline={"text": "當局이 개편합니다.", "fact_ids": ["A01.F01"]}))
    assert not report.passed()

    provider = FakeProvider(model="fake-p3", response=json.dumps(payload(), ensure_ascii=False))
    fixed, fixed_report = rewrite(
        facts_of(), plan_of(2), segment, report.violations(), provider, attempt=2
    )
    assert fixed_report.passed(), fixed_report.summary()
    assert fixed_report.attempt == 2
    assert [t.turn_uid for t in fixed.turns] == [t.turn_uid for t in segment.turns]


def test_rewrite_prompt_carries_violations_and_previous_text():
    segment, report, _ = run(payload(headline={"text": "當局이 개편합니다.", "fact_ids": ["A01.F01"]}))
    provider = FakeProvider(response=json.dumps(payload(), ensure_ascii=False))
    rewrite(facts_of(), plan_of(2), segment, report.violations(), provider, attempt=2)

    prompt = provider.calls[0].prompt
    assert "한자를 한글로" in prompt
    assert "當局이 개편합니다." in prompt, "유지할 문장을 글자 그대로 봐야 한다"
    assert "A01.T001" in prompt


def test_last_attempt_tells_the_model_to_drop_content():
    segment, report, _ = run(payload(headline={"text": "當局", "fact_ids": ["A01.F01"]}))
    provider = FakeProvider(response=json.dumps(payload(), ensure_ascii=False))
    rewrite(
        facts_of(), plan_of(2), segment, report.violations(), provider, attempt=3, max_attempts=3
    )
    assert "마지막 시도" in provider.calls[0].prompt


def test_violations_only_carry_hard_findings():
    """리포트 항목을 재작성 지시로 넘기면 길이를 채우려고 내용을 지어낸다."""
    data = payload()
    data["pairs"][0]["answer"]["text"] = "짧습니다."
    data["pairs"][1]["answer"]["text"] = "當局입니다."
    _, report, _ = run(data)

    codes = {v.instruction for v in report.violations()}
    assert any("한자" in c for c in codes)
    assert not any("기준" in c for c in codes)


def test_violation_instructions_come_from_code_not_the_judge():
    """게이트 정책을 바꿀 때 프롬프트를 건드리지 않는다."""
    _, report, _ = run(payload(headline={"text": "當局", "fact_ids": ["A01.F01"]}))
    violation = report.violations()[0]
    assert isinstance(violation, Violation)
    assert violation.instruction.startswith("한자를")


# ── 메타데이터 ────────────────────────────────────────────────────────


def test_report_records_model_and_prompt_version():
    _, report, _ = run(payload())
    assert report.model == "fake-p3"
    assert report.prompt_digest
