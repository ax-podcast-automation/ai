"""J1 — 사실성 하드 게이트.

이 프로젝트의 본체다. 발표의 핵심 숫자(Judge와 사람의 일치도)가 여기서 나온다.
그래서 테스트의 주제는 "판정이 맞는가"가 아니라 **"판정이 어떻게 집계되는가"** 다.
판정은 모델이 하고 집계는 코드가 하며, 게이트 정책을 바꿀 때 프롬프트를 건드리지
않는다는 것이 설계의 뼈대다(설계 문서 3장 원칙 1).

후처리 네 단계가 핵심이다.

    span 존재 검증   Judge가 대본에 없는 span을 지어냈으면 REJECTED
    QUOTE_ALTERED    원문이 그대로 있으면 코드가 오탐으로 확정
    ABSTAIN 재샘플   애매한 것을 강제로 찍게 하면 그게 노이즈의 주 원인이다
    턴·기사 집계     코드가 한다
"""

from __future__ import annotations

import json

import pytest

from ax_podcast.config import GateConfig, RetryConfig
from ax_podcast.contracts import (
    FactCard,
    FactSet,
    Segment,
    Turn,
)
from ax_podcast.judges import j1_factuality as j1
from ax_podcast.providers.fake import FakeProvider

QUOTE = "정부의 직접적인 재정 투자가 필요하다"
SPEAKER = "황인성 한국사립대학총장협의회 사무총장"


def facts_of() -> FactSet:
    return FactSet(
        article_ref="A01",
        cards=[
            FactCard(
                fact_id="A01.F01",
                article_ref="A01",
                type="FACT",
                text="정부는 교부금 산정 방식 개편을 검토하고 있습니다.",
            ),
            FactCard(
                fact_id="A01.F02",
                article_ref="A01",
                type="OPINION",
                text="대학에 대한 정부의 직접 재정 투자가 필요합니다.",
                speaker=SPEAKER,
                quote=QUOTE,
            ),
        ],
    )


def answer(qid: str, verdict: str, **extra) -> dict:
    return {"question_id": qid, "verdict": verdict, "explanation": "설명", **extra}


def response(*answers: dict, turn_uid: str = "A01.P01") -> str:
    return json.dumps({"turn_uid": turn_uid, "answers": list(answers)}, ensure_ascii=False)


ALL_PASS = (answer("Q1", "PASS"), answer("Q2", "PASS"), answer("Q3", "PASS"))


def answer_turn(text: str, *, fact_ids: list[str] | None = None) -> Segment:
    return Segment(
        segment_id="S01",
        article_ref="A01",
        order=1,
        topic_label="교부금",
        turns=[
            Turn(
                turn_uid="A01.P01",
                article_ref="A01",
                role="NEWS",
                origin="P3",
                text=text,
                fact_ids=fact_ids or ["A01.F02"],
            )
        ],
    )


def judge(segment: Segment, provider: FakeProvider, **kw):
    kw.setdefault("retry", RetryConfig(abstain_resample=1))
    return j1.judge_article(facts_of(), segment, provider, **kw)


# ── 범위 — 무엇을 판정하고 무엇을 건너뛰는가 ─────────────────────────


def test_template_turns_are_not_judged():
    """고정 문구는 코드가 넣었다. 판정할 것이 없다."""
    segment = Segment(
        segment_id="S01",
        article_ref="A01",
        order=1,
        topic_label="x",
        turns=[
            Turn(
                turn_uid="X.OPEN.1",
                role="OPENING",
                origin="template",
                verified_by="code",
                text="가장 빠르고 정확한 오늘의 소식",
            ),
            answer_turn("황 사무총장은 투자가 필요하다고 말했습니다.").turns[0],
        ],
    )
    assert [t.turn_uid for t in j1.targets(segment)] == ["A01.P01"]


def test_already_verified_turns_are_skipped():
    """사람이 고친 턴은 재판정하지 않는다 (origin: human)."""
    segment = answer_turn("투자가 필요합니다.")
    segment.turns[0] = segment.turns[0].model_copy(
        update={"origin": "human", "verified_by": "human"}
    )
    assert j1.targets(segment) == []


def test_j1_sees_the_paragraph_text():
    turn = answer_turn("개편이 검토되고 있습니다.").turns[0]
    assert j1.judged_text(turn) == "개편이 검토되고 있습니다."


def test_declared_ids_are_the_paragraph_cards():
    turn = answer_turn("개편입니다.", fact_ids=["A01.F02", "A01.F01", "A01.F02"]).turns[0]
    assert j1.declared_ids(turn) == ["A01.F02", "A01.F01"]


def test_only_unverified_paragraphs_are_judged():
    """문단 재작성(L1) 뒤 다시 부르면 바뀐 문단만 판정된다 — 통과한 문단은 표시가 있다."""
    segment = answer_turn("투자가 필요하다는 지적이 나옵니다.")
    segment.turns[0] = segment.turns[0].model_copy(update={"verified_by": "J1"})
    segment.turns.append(
        Turn(turn_uid="A01.P02", article_ref="A01", role="NEWS", origin="P3",
             text="정부는 개편을 검토하고 있습니다.", fact_ids=["A01.F01"])
    )
    provider = FakeProvider(response=response(*ALL_PASS))
    judge(segment, provider)
    assert len(provider.calls) == 1
    assert "정부는 개편을 검토하고 있습니다." in provider.calls[0].prompt


# ── 캐싱 — 비용이 여기서 결정된다 ────────────────────────────────────


def test_rubric_and_cards_are_one_shared_prefix():
    """한 기사의 턴 전부가 같은 블록을 본다. 턴 수만큼 곱해지면 안 된다."""
    segment = answer_turn("황 사무총장은 투자가 필요하다고 말했습니다.")
    segment.turns.append(
        Turn(
            turn_uid="A01.P02",
            article_ref="A01",
            role="NEWS",
            origin="P3",
            text="그렇다면 언제 시행됩니까?",
        )
    )
    provider = FakeProvider(model="fake-j1", response=response(*ALL_PASS))
    judge(segment, provider)

    assert len(provider.calls) == 2
    assert len({c.cache_prefix for c in provider.calls}) == 1, "프리픽스가 달라지면 캐시가 깨진다"
    prefix = provider.calls[0].cache_prefix
    assert "【 Q1 】" in prefix and "A01.F01" in prefix
    # 턴은 가변부에 있어야 한다.
    assert "A01.P02" not in prefix


def test_turn_text_goes_in_the_volatile_part():
    provider = FakeProvider(response=response(*ALL_PASS))
    judge(answer_turn("투자가 필요하다는 지적이 나옵니다."), provider)
    assert "투자가 필요하다는 지적이 나옵니다." in provider.calls[0].prompt


def test_closed_world_is_stated_in_the_system_prompt():
    provider = FakeProvider(response=response(*ALL_PASS))
    judge(answer_turn("투자가 필요합니다."), provider)
    assert "존재하지 않는 것으로 간주" in provider.calls[0].system


def test_token_usage_is_tallied():
    """캐시가 실제로 걸렸는지를 숫자로 확인한다."""
    provider = FakeProvider(response=response(*ALL_PASS))
    _, report = judge(answer_turn("투자가 필요합니다."), provider)
    assert report.input_tokens > 0
    assert report.cached_tokens > 0


# ── 후처리 ① span 존재 검증 ──────────────────────────────────────────


def test_fabricated_span_is_rejected():
    """Judge가 대본에 없는 span을 지어냈다. 통짜 판정이면 검증할 대상 자체가 없다."""
    verdict, report = judge(
        answer_turn("황 사무총장은 투자가 필요하다고 말했습니다."),
        FakeProvider(
            response=response(
                answer("Q1", "VIOLATION", span="대본에 없는 문장입니다"),
                answer("Q2", "PASS"),
                answer("Q3", "PASS"),
            )
        ),
    )
    assert verdict.turns[0].answers[0].verdict == "REJECTED"
    assert report.rejected_spans == 1
    assert report.passed(), "기각된 위반으로 재작성을 돌리지 않는다"


def test_real_span_survives():
    verdict, report = judge(
        answer_turn("이번 조치는 실효성이 부족합니다."),
        FakeProvider(
            response=response(
                answer("Q1", "PASS"),
                answer("Q2", "PASS"),
                answer("Q3", "VIOLATION", span="실효성이 부족합니다", subtype="UNATTRIBUTED"),
            )
        ),
    )
    assert verdict.turns[0].answers[2].verdict == "VIOLATION"
    assert report.rejected_spans == 0
    assert not report.passed()


def test_violation_without_span_cannot_be_built():
    """계약이 막는다. span 없는 위반은 검증할 수 없다."""
    _, report = judge(
        answer_turn("투자가 필요합니다."),
        FakeProvider(
            response=response(
                answer("Q1", "VIOLATION"), answer("Q2", "PASS"), answer("Q3", "PASS")
            )
        ),
    )
    # 계약 위반이므로 ABSTAIN 으로 떨어지고, 보수적으로 FAIL 이 된다.
    assert report.verdict.turns[0].answers[0].verdict == "ABSTAIN"
    assert not report.passed()


# ── 후처리 ② QUOTE_ALTERED 코드 확정 ─────────────────────────────────


def test_quote_altered_is_rejected_when_the_original_is_present():
    """인용은 복사 강제라 코드 대조가 작동한다. 숫자는 그렇지 않다(설계 문서 2장)."""
    text = f"{SPEAKER}은 '{QUOTE}'고 말했습니다."
    verdict, report = judge(
        answer_turn(text),
        FakeProvider(
            response=response(
                answer("Q1", "PASS"),
                answer("Q2", "PASS"),
                answer("Q3", "VIOLATION", span=f"'{QUOTE}'", subtype="QUOTE_ALTERED"),
            )
        ),
    )
    assert verdict.turns[0].answers[2].verdict == "REJECTED"
    assert report.rejected_quotes == 1
    assert report.passed()


def test_quote_altered_stands_when_the_original_is_absent():
    verdict, report = judge(
        answer_turn(f"{SPEAKER}은 '재정 투자가 절실하다'고 말했습니다."),
        FakeProvider(
            response=response(
                answer("Q1", "PASS"),
                answer("Q2", "PASS"),
                answer("Q3", "VIOLATION", span="'재정 투자가 절실하다'", subtype="QUOTE_ALTERED"),
            )
        ),
    )
    assert verdict.turns[0].answers[2].verdict == "VIOLATION"
    assert report.rejected_quotes == 0
    assert not report.passed()


# ── 후처리 ③ ABSTAIN 재샘플 ──────────────────────────────────────────


def test_abstain_triggers_a_resample_and_majority_wins():
    provider = FakeProvider(
        responses=[
            response(answer("Q1", "ABSTAIN"), answer("Q2", "PASS"), answer("Q3", "PASS")),
            response(*ALL_PASS),
            response(*ALL_PASS),
        ]
    )
    verdict, report = judge(
        answer_turn("투자가 필요하다는 지적이 나옵니다."),
        provider,
        retry=RetryConfig(abstain_resample=3),
    )
    assert len(provider.calls) == 3
    assert verdict.turns[0].answers[0].verdict == "PASS"
    assert report.resampled_turns == ["A01.P01"]
    assert report.passed()


def test_persistent_abstain_fails_conservatively():
    """미탐의 비용이 오탐의 비용보다 크다. 애매하면 FAIL 쪽으로 기운다."""
    abstain = response(answer("Q1", "ABSTAIN"), answer("Q2", "PASS"), answer("Q3", "PASS"))
    _, report = judge(
        answer_turn("투자가 필요합니다."),
        FakeProvider(responses=[abstain, abstain, abstain]),
        retry=RetryConfig(abstain_resample=3),
    )
    assert not report.passed()


def test_majority_breaks_ties_toward_the_heavier_verdict():
    violation = j1.JudgeAnswer(question_id="Q1", verdict="VIOLATION", explanation="x", span="s")
    passing = j1.JudgeAnswer(question_id="Q1", verdict="PASS", explanation="x")
    chosen = j1.majority([[violation], [passing]])
    assert chosen[0].verdict == "VIOLATION"


def test_no_resample_when_nothing_abstains():
    """재샘플이 거의 일어나지 않아야 비용이 늘지 않는다."""
    provider = FakeProvider(response=response(*ALL_PASS))
    _, report = judge(
        answer_turn("투자가 필요합니다."), provider, retry=RetryConfig(abstain_resample=3)
    )
    assert len(provider.calls) == 1
    assert report.resampled_turns == []


# ── 응답이 깨졌을 때 ─────────────────────────────────────────────────


def test_missing_question_becomes_abstain_not_pass():
    """문항이 사라지면 그 문항은 판정받지 않은 것이고, 집계가 그것을 통과로 읽으면 안 된다."""
    answers = j1.parse_answers({"answers": [answer("Q1", "PASS")]})
    assert [a.question_id for a in answers] == ["Q1", "Q2", "Q3"]
    assert [a.verdict for a in answers] == ["PASS", "ABSTAIN", "ABSTAIN"]


def test_unknown_question_id_is_ignored():
    answers = j1.parse_answers({"answers": [answer("Q9", "PASS"), answer("Q1", "PASS")]})
    assert answers[0].verdict == "PASS"
    assert answers[1].verdict == "ABSTAIN"


def test_subtype_on_q1_is_dropped():
    """subtype 은 Q3 전용이다. 계약이 막는다."""
    answers = j1.parse_answers(
        {"answers": [answer("Q1", "PASS", subtype="UNATTRIBUTED"), *ALL_PASS[1:]]}
    )
    assert answers[0].subtype is None


# ── tier — intro_strict ──────────────────────────────────────────────


def test_every_paragraph_is_critical():
    """낭독에는 인트로 역할이 없다. `intro_strict` 와 무관하게 모든 문단이 게이트 대상이다."""
    _, report = judge(
        answer_turn("이번 조치는 실효성이 부족합니다."),
        FakeProvider(
            response=response(
                answer("Q1", "PASS"),
                answer("Q2", "PASS"),
                answer("Q3", "VIOLATION", span="실효성이 부족합니다", subtype="UNATTRIBUTED"),
            )
        ),
        gates=GateConfig(intro_strict=False),
    )
    assert not report.passed()


# ── 재작성 지시 ───────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("qid", "subtype", "needle"),
    [
        ("Q1", None, "검토"),
        ("Q2", None, "전망"),
        ("Q3", "UNATTRIBUTED", "귀속"),
        ("Q3", "QUOTE_ALTERED", "글자 그대로"),
        ("Q3", "MISATTRIBUTED", "출처를 잘못"),
    ],
)
def test_instruction_comes_from_a_code_template(qid: str, subtype: str | None, needle: str):
    """LLM이 자유 서술하면 재작성 방향이 흔들린다."""
    extra = {"subtype": subtype} if subtype else {}
    verdict, _ = judge(
        answer_turn("이번 조치는 실효성이 부족합니다."),
        FakeProvider(
            response=response(
                *[
                    answer(q, "VIOLATION", span="실효성이 부족합니다", **extra)
                    if q == qid
                    else answer(q, "PASS")
                    for q in ("Q1", "Q2", "Q3")
                ]
            )
        ),
    )
    violations = j1.violations_from(verdict)
    assert len(violations) == 1
    assert needle in violations[0].instruction


def test_rejected_violations_are_not_sent_to_rewrite():
    """Judge 오탐으로 재작성을 돌리면 통과한 문장이 망가진다."""
    verdict, _ = judge(
        answer_turn("투자가 필요하다는 지적이 나옵니다."),
        FakeProvider(
            response=response(
                answer("Q1", "VIOLATION", span="대본에 없는 문장"),
                answer("Q2", "PASS"),
                answer("Q3", "PASS"),
            )
        ),
    )
    assert j1.violations_from(verdict) == []


# ── mark_verified — 다시 판정할 범위를 정한다 ─────────────────────────────────


def test_passing_turns_are_marked_verified():
    """이게 없으면 L1 뒤 재판정이 통과한 문단까지 다시 본다."""
    segment = answer_turn("투자가 필요하다는 지적이 나옵니다.")
    _, report = judge(segment, FakeProvider(response=response(*ALL_PASS)))
    marked = j1.mark_verified(segment, report)

    assert marked.turns[0].verified_by == "J1"
    assert [t.turn_uid for t in marked.turns if t.verified_by is None] == []


def test_failing_turns_are_not_marked():
    segment = answer_turn("이번 조치는 실효성이 부족합니다.")
    _, report = judge(
        segment,
        FakeProvider(
            response=response(
                answer("Q1", "PASS"),
                answer("Q2", "PASS"),
                answer("Q3", "VIOLATION", span="실효성이 부족합니다", subtype="UNATTRIBUTED"),
            )
        ),
    )
    marked = j1.mark_verified(segment, report)
    assert marked.turns[0].verified_by is None


def test_template_turns_keep_their_code_verification():
    segment = answer_turn("투자가 필요하다는 지적이 나옵니다.")
    segment.turns.append(
        Turn(
            turn_uid="X.CLOSE.1",
            role="CLOSING",
            origin="template",
            verified_by="code",
            text="오늘 준비한 소식은 여기까지입니다.",
        )
    )
    _, report = judge(segment, FakeProvider(response=response(*ALL_PASS)))
    marked = j1.mark_verified(segment, report)
    assert marked.turns[1].verified_by == "code"


# ── 메타데이터 ────────────────────────────────────────────────────────


def test_report_records_model_and_prompt_version():
    """이 라벨이 어느 실행·어느 프롬프트의 출력인가. 없으면 숫자를 나중에 못 쓴다."""
    _, report = judge(
        answer_turn("투자가 필요합니다."), FakeProvider(model="fake-j1", response=response(*ALL_PASS))
    )
    assert report.model == "fake-j1"
    assert report.prompt_digest
    assert report.attempt == 1


def test_attempt_is_carried_into_every_turn_verdict():
    """j1/{ref}/attempt_{n}.json 이 캘리브레이션 라벨링 대상이다."""
    verdict, report = judge(
        answer_turn("투자가 필요합니다."), FakeProvider(response=response(*ALL_PASS)), attempt=2
    )
    assert verdict.attempt == 2
    assert all(t.attempt == 2 for t in verdict.turns)
    assert report.attempt == 2
