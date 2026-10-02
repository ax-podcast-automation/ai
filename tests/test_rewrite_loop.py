"""P3 ↔ J1 재작성 루프.

단계를 따로 테스트하면 각자 통과하면서 배관이 끊겨 있을 수 있다. 여기서 확인하는 것은
**J1의 위반 판정이 P3가 쓸 수 있는 지시로 건너가는가** 다.

    P3 draft → [코드검증] → J1 judge → FAIL → P3 rewrite → J1 judge → PASS
                                              ↑ 최대 3회

이 루프의 오케스트레이션은 pipeline.py 소관이고, 여기서는 넘겨주는 값이 맞물리는지만 본다.
"""

from __future__ import annotations

import json

from ax_podcast.config import RetryConfig
from ax_podcast.contracts import FactCard, FactSet, Violation
from ax_podcast.judges import j1_factuality as j1
from ax_podcast.providers.fake import FakeProvider
from ax_podcast.stages.p3_script import draft, rewrite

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


def plan_of() -> dict:
    return {
        "article_ref": "A01",
        "pairs": 2,
        "topic_label": "교육교부금",
        "topic_label_origin": "llm_shortened",
        "intro": {"fact_ids": ["A01.F01"], "focus": "개편"},
        "beats": [
            {"beat_id": "B01", "fact_ids": ["A01.F01"], "asks_about": ["A01.F01"], "focus": "내용"},
            {"beat_id": "B02", "fact_ids": ["A01.F02"], "asks_about": ["A01.F02"], "focus": "의견"},
        ],
    }


#: 코드 검증은 통과하지만 J1만 잡을 수 있는 위반. 귀속과 인용은 지켰고,
#: 마지막 문장이 어떤 카드로도 근거 지을 수 없는 미래 전망이다(Q2).
#:
#: 귀속 누락(Q3 UNATTRIBUTED)은 쓰지 않는다 — P3의 결정론 검사가 발화자 이름이
#: 아예 없는 경우를 이미 잡으므로 J1까지 가지 않는다. 둘은 겹치는 게 아니라
#: 거친 경우를 앞에서 걷어내고 미묘한 경우만 Judge에게 남기는 구조다(원칙 1).
BAD_ANSWER = (
    f"{SPEAKER}은 '{QUOTE}'고 설명했습니다. 정부는 교부금 산정 방식 개편을 검토하고 있습니다. "
    "내년에는 문제가 재발하지 않을 것으로 보입니다."
)
GOOD_ANSWER = (
    f"{SPEAKER}은 '{QUOTE}'고 설명했습니다. 정부는 교부금 산정 방식 개편을 검토하고 있습니다. "
    "구체적인 방식은 아직 확정되지 않았습니다."
)
FILLER = (
    "정부는 교부금 산정 방식 개편을 검토하고 있습니다. 개편 방향은 아직 확정되지 않았습니다. "
    "검토가 끝나면 세부 내용이 공개될 예정입니다."
)


def script(second_answer: str) -> str:
    return json.dumps(
        {
            "headline": {
                "text": "정부가 교부금 산정 방식 개편을 검토하고 있습니다.",
                "fact_ids": ["A01.F01"],
            },
            "question": {"text": "어떤 방식으로 바뀔 예정입니까?", "premise_fact_ids": []},
            "pairs": [
                {
                    "beat_id": "B01",
                    "answer": {"text": FILLER, "fact_ids": ["A01.F01"]},
                    "followup": None,
                },
                {
                    "beat_id": "B02",
                    "answer": {"text": second_answer, "fact_ids": ["A01.F02"]},
                    "followup": {
                        "text": "그렇다면 대학 쪽 의견은 어떻습니까?",
                        "premise_fact_ids": [],
                    },
                },
            ],
        },
        ensure_ascii=False,
    )


def judge_response(turn_uid: str, *answers: dict) -> str:
    return json.dumps({"turn_uid": turn_uid, "answers": list(answers)}, ensure_ascii=False)


def answer(qid: str, verdict: str, **extra) -> dict:
    return {"question_id": qid, "verdict": verdict, "explanation": "설명", **extra}


PASS3 = (answer("Q1", "PASS"), answer("Q2", "PASS"), answer("Q3", "PASS"))


def j1_provider_failing_on(turn_uid: str) -> FakeProvider:
    """해당 턴만 위반으로 보고 나머지는 통과시킨다."""
    return FakeProvider(
        model="fake-j1",
        match={
            f"turn_uid: {turn_uid}": judge_response(
                turn_uid,
                answer("Q1", "PASS"),
                answer("Q2", "VIOLATION", span="내년에는 문제가 재발하지 않을 것으로 보입니다"),
                answer("Q3", "PASS"),
            )
        },
        response=judge_response("x", *PASS3),
    )


def test_the_loop_closes():
    """J1이 잡은 위반이 P3 재작성으로 건너가 다시 통과한다."""
    facts, plan = facts_of(), plan_of()

    segment, code_report = draft(
        facts, plan, FakeProvider(model="fake-p3", response=script(BAD_ANSWER))
    )
    assert code_report.passed(), "코드 검증은 통과한다 — 이 위반은 판단이 필요한 종류다"

    verdict, j1_report = j1.judge_article(
        facts, segment, j1_provider_failing_on("A01.T004"), retry=RetryConfig(abstain_resample=1)
    )
    assert not j1_report.passed()

    violations = j1.violations_from(verdict)
    assert {v.question_id for v in violations} == {"Q2"}
    assert all(isinstance(v, Violation) for v in violations)

    fixed, _ = rewrite(
        facts,
        plan,
        segment,
        violations,
        FakeProvider(model="fake-p3", response=script(GOOD_ANSWER)),
        attempt=2,
    )
    _, retry_report = j1.judge_article(
        facts,
        fixed,
        FakeProvider(response=judge_response("x", *PASS3)),
        attempt=2,
        retry=RetryConfig(abstain_resample=1),
    )
    assert retry_report.passed()
    assert retry_report.attempt == 2


def test_turn_uids_survive_the_rewrite():
    """재시도 이력과 사람 라벨이 어긋나지 않으려면 id가 불변이어야 한다."""
    facts, plan = facts_of(), plan_of()
    segment, _ = draft(facts, plan, FakeProvider(response=script(BAD_ANSWER)))
    verdict, _ = j1.judge_article(
        facts, segment, j1_provider_failing_on("A01.T004"), retry=RetryConfig(abstain_resample=1)
    )

    fixed, _ = rewrite(
        facts,
        plan,
        segment,
        j1.violations_from(verdict),
        FakeProvider(response=script(GOOD_ANSWER)),
        attempt=2,
    )
    assert [t.turn_uid for t in fixed.turns] == [t.turn_uid for t in segment.turns]


def test_rewrite_prompt_carries_the_judge_spans():
    """span 과 지시가 함께 가야 재생성이 찍기에서 수정으로 바뀐다."""
    facts, plan = facts_of(), plan_of()
    segment, _ = draft(facts, plan, FakeProvider(response=script(BAD_ANSWER)))
    verdict, _ = j1.judge_article(
        facts, segment, j1_provider_failing_on("A01.T004"), retry=RetryConfig(abstain_resample=1)
    )

    p3 = FakeProvider(response=script(GOOD_ANSWER))
    rewrite(facts, plan, segment, j1.violations_from(verdict), p3, attempt=2)

    prompt = p3.calls[0].prompt
    assert "내년에는 문제가 재발하지 않을 것으로 보입니다" in prompt, "문제 span"
    assert "전망" in prompt, "코드 템플릿 지시"
    assert "A01.T004" in prompt, "어느 턴인지"
    assert BAD_ANSWER in prompt, "유지할 문장을 글자 그대로 봐야 한다"


def test_cards_stay_the_cache_prefix_across_the_loop():
    """초안과 재작성이 같은 카드 블록을 본다. 루프가 돌수록 캐시가 값을 한다."""
    facts, plan = facts_of(), plan_of()
    p3 = FakeProvider(response=script(BAD_ANSWER))
    segment, _ = draft(facts, plan, p3)

    rewrite(facts, plan, segment, [], p3, attempt=2)
    assert len({c.cache_prefix for c in p3.calls}) == 1


def test_code_checks_run_before_j1():
    """결정론으로 잡히는 것에 Judge 호출을 쓰지 않는다."""
    facts, plan = facts_of(), plan_of()
    broken = json.loads(script(BAD_ANSWER))
    broken["headline"]["text"] = "當局이 개편합니다."

    segment, code_report = draft(
        facts, plan, FakeProvider(response=json.dumps(broken, ensure_ascii=False))
    )
    assert not code_report.passed()
    assert "CHARSET_HANJA" in {f.code for f in code_report.hard}
    # 이 단계에서 J1을 호출하지 않고 바로 재작성으로 간다.
    assert code_report.violations()


def test_marked_segment_leaves_nothing_for_j2():
    """J1을 통과한 꼭지는 J2 검사 범위에서 빠진다. 같은 문장에 두 판정이 붙으면 안 된다."""
    facts, plan = facts_of(), plan_of()
    segment, _ = draft(facts, plan, FakeProvider(response=script(GOOD_ANSWER)))
    _, report = j1.judge_article(
        facts,
        segment,
        FakeProvider(response=judge_response("x", *PASS3)),
        retry=RetryConfig(abstain_resample=1),
    )
    marked = j1.mark_verified(segment, report)

    assert report.passed()
    assert all(t.verified_by == "J1" for t in marked.turns)


def test_deterministic_checks_catch_the_crude_attribution_case():
    """발화자 이름이 아예 없는 경우는 코드가 잡는다. Judge 호출을 아낀다.

    J1 Q3 가 남겨 받는 것은 미묘한 경우다 — 이름은 있는데 엉뚱한 사람에게 붙인
    오귀속, 인용을 다듬은 변형. 정답이 결정론적으로 알려진 것은 코드가 내린다.
    """
    facts, plan = facts_of(), plan_of()
    blunt = json.loads(script("이번 조치는 실효성이 부족합니다. " + FILLER))

    _, report = draft(facts, plan, FakeProvider(response=json.dumps(blunt, ensure_ascii=False)))
    assert "UNATTRIBUTED_OPINION" in {f.code for f in report.hard}
