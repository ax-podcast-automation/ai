"""J2 — 통합 검증.

J1까지 통과한 문장은 전부 검증을 받았다. P4b가 브릿지를 만들면서 아무도 본 적 없는
문장이 섞이고, J2의 존재 이유는 그 하나다. 그래서 첫 번째 주제는 **범위**다 —
J2가 J1이 이미 본 문장을 다시 판정하면 같은 문장에 두 판정이 붙어 캘리브레이션이 오염된다.

두 번째 주제는 **게이트가 하나뿐**이라는 것이다. 자연스러움·반복·길이는 기준선이
불명확해서 게이트로 세우면 오탐이 재시도 루프를 태운다.
"""

from __future__ import annotations

import json
from datetime import date

import pytest

from ax_podcast.contracts import (
    Article,
    BridgeParts,
    EpisodeScript,
    Part,
    Segment,
    Turn,
)
from ax_podcast.judges import j2_integration as j2
from ax_podcast.providers.fake import FakeProvider
from ax_podcast.stages import p4_merge as p4
from ax_podcast.text import budget

BROADCAST = date(2026, 9, 29)
RECAP = "개편의 폭이 상당하다는 말씀이시군요."
BRIDGE = "한편 직무발명제도 소식도 들어와 있습니다."
BRIDGE_JSON = json.dumps(
    {"recap": RECAP, "bridge": BRIDGE, "relation": "shift"}, ensure_ascii=False
)
GATE_PASS = json.dumps(
    {"verdict": "PASS", "span": "", "explanation": "두 자료 안"}, ensure_ascii=False
)
NAT_JSON = json.dumps({"score": 3, "comment": "기계적으로 번갈아 든다"}, ensure_ascii=False)

ANSWERS = [
    "1972년 도입 이후 교부금은 내국세의 20.7%를 재원으로 배분해 왔습니다.",
    "복잡한 절차를 간소화하는 것이 개선안의 핵심입니다.",
    "3개 대학 학생들이 축제에 참여했습니다.",
    "자정 85초 전을 가리키고 있다는 설명입니다.",
]
HEADLINES = [
    "지방교육재정교부금의 내국세 연동 방식이 폐지됩니다.",
    "지식재산처가 직무발명제도 개선 방안을 발표했습니다.",
    "연합 축제 트로이카가 막을 내렸습니다.",
    "지구 종말시계가 자정 85초 전을 가리킵니다.",
]
LABELS = ["교육교부금", "직무발명제도", "트로이카", "종말시계"]


def pick(items: list[str], n: int) -> str:
    """꼭지 수가 자료 수에 따라 바뀐다. 픽스처가 어느 크기에서도 돌아야 한다."""
    return items[(n - 1) % len(items)]


def segment(n: int, *, answer: str | None = None) -> Segment:
    ref = f"A{n:02d}"
    return Segment(
        segment_id=f"S{n:02d}",
        article_ref=ref,
        order=n,
        topic_label=pick(LABELS, n),
        turns=[
            Turn(
                turn_uid=f"{ref}.T001",
                article_ref=ref,
                speaker="ANCHOR",
                role="LEAD_Q",
                origin="P3",
                verified_by="J1",
                text="",
                parts=BridgeParts(
                    headline=Part(
                        text=pick(HEADLINES, n),
                        origin="P3",
                        verified_by="J1",
                        fact_ids=[f"{ref}.F01"],
                    ),
                    question=Part(text="어떤 내용입니까?", origin="P3", verified_by="J1"),
                ),
            ),
            Turn(
                turn_uid=f"{ref}.T002",
                article_ref=ref,
                speaker="REPORTER",
                role="ANSWER",
                origin="P3",
                verified_by="J1",
                text=answer if answer is not None else pick(ANSWERS, n),
                fact_ids=[f"{ref}.F01"],
            ),
        ],
    )


def assembled(
    count: int = 3,
    *,
    bridge_json: str = BRIDGE_JSON,
    bridge_responses: list[str] | None = None,
    answers: list[str] | None = None,
):
    arts = [
        Article(article_ref=f"A{i:02d}", source_id=f"S{i:02d}", order=i, title=f"제목{i}", body="본문")
        for i in range(1, count + 1)
    ]
    segs = [
        segment(i, answer=answers[i - 1] if answers else None)
        for i in range(1, count + 1)
    ]
    merged, _ = p4.merge(arts, segs, episode_id="E1", run_id="r1")
    provider = (
        FakeProvider(responses=bridge_responses)
        if bridge_responses
        else FakeProvider(response=bridge_json)
    )
    slots, _ = p4.make_bridges(merged, provider)
    final, _ = p4.assemble(merged, "둥실둥실", BROADCAST, bridges=slots)
    return final


def judge(script: EpisodeScript, *, gate: str = GATE_PASS, naturalness: str = NAT_JSON):
    gate_provider = FakeProvider(model="fake-j2", response=gate)
    nat_provider = FakeProvider(response=naturalness)
    report = j2.judge_episode(script, gate_provider, naturalness_provider=nat_provider)
    return report, gate_provider, nat_provider


# ── 범위 — 아직 아무도 안 본 문장만 ──────────────────────────────────


def test_j2_judges_only_p4b_parts():
    """J1이 이미 본 문장을 다시 판정하면 같은 문장에 두 판정이 붙는다."""
    script = assembled(3)
    found = j2.targets(script)

    assert [t.turn_uid for _, t, _ in found] == ["A02.T001", "A03.T001"]
    for _, _, text in found:
        assert RECAP in text and BRIDGE in text
        # J1이 본 part 는 대상에 들어가지 않는다.
        assert HEADLINES[1] not in text and "어떤 내용입니까?" not in text


def test_first_segment_has_no_bridge_to_judge():
    """첫 꼭지에는 이전 꼭지가 없다. 판정할 브릿지가 없다."""
    script = assembled(3)
    assert "A01.T001" not in [t.turn_uid for _, t, _ in j2.targets(script)]


def test_unverified_turns_match_the_j2_scope():
    """P4c가 브릿지 part를 붙일 때 턴 수준 verified_by 를 비워야 계약이 맞는다."""
    script = assembled(3)
    scoped = [t.turn_uid for _, t, _ in j2.targets(script)]
    assert [t.turn_uid for t in script.unverified()] == scoped


def test_template_turns_are_never_judged():
    script = assembled(2)
    judged = {t.turn_uid for _, t, _ in j2.targets(script)}
    assert "X.OPEN.1" not in judged and "X.CLOSE.1" not in judged


def test_already_verified_bridge_is_skipped():
    """재시도에서 통과한 브릿지를 다시 판정하지 않는다."""
    script = assembled(2)
    report, _, _ = judge(script)
    marked = j2.mark_verified(script, report)
    assert j2.targets(marked) == []


# ── G — 게이트 ───────────────────────────────────────────────────────


def test_gate_prompt_has_only_the_two_sources():
    """브릿지의 닫힌 세계는 직전 리포터 발언 하나와 다음 기사 이름 한 줄이다."""
    provider = FakeProvider(response=GATE_PASS)
    j2.gate_bridge(ANSWERS[0], "직무발명제도", f"{RECAP} {BRIDGE}", provider, turn_uid="X.BR.A01-A02")

    prompt = provider.calls[0].prompt
    assert ANSWERS[0] in prompt
    assert "직무발명제도" in prompt
    assert RECAP in prompt
    # 다음 기사 본문은 J2에도 주지 않는다.
    assert "지식재산처가" not in prompt


def test_one_question_not_three():
    """판정 대상이 문장 서너 개다. 유형별로 나누면 문항 수만 늘고 품질은 안 오른다."""
    script = assembled(3)
    _, gate, _ = judge(script)
    assert len(gate.calls) == 2, "브릿지 수만큼. 문항 분해를 하지 않는다"


def test_llm_call_count_is_bridges_plus_one():
    script = assembled(4)
    _, gate, nat = judge(script)
    assert len(gate.calls) == 3
    assert len(nat.calls) == 1


def test_fail_is_a_gate():
    fail = json.dumps(
        {"verdict": "FAIL", "span": BRIDGE, "explanation": "없던 내용"}, ensure_ascii=False
    )
    report, _, _ = judge(assembled(2), gate=fail)
    assert not report.passed()
    assert report.failed_bridges() == ["A02.T001"]


def test_fabricated_span_is_rejected():
    """Judge가 대상에 없는 span을 지어냈다. J1과 같은 후처리다."""
    bad = json.dumps(
        {"verdict": "FAIL", "span": "대상에 없는 문장입니다", "explanation": "x"}, ensure_ascii=False
    )
    verdict = j2.gate_bridge("직전", "라벨", f"{RECAP} {BRIDGE}", FakeProvider(response=bad))
    assert verdict.verdict == "PASS"
    assert verdict.rejected_span


def test_unknown_verdict_is_not_read_as_pass():
    """미탐의 비용이 오탐보다 크다. 모르는 값은 FAIL 쪽으로 기운다."""
    verdict = j2.gate_bridge("a", "b", "c", FakeProvider(response='{"verdict": "MAYBE"}'))
    assert verdict.verdict == "FAIL"


def test_failed_bridge_keeps_its_uid_for_retry():
    """turn_uid 가 불변이므로 재시도 이력이 한 ID에 누적된다."""
    fail = json.dumps(
        {"verdict": "FAIL", "span": BRIDGE, "explanation": "x"}, ensure_ascii=False
    )
    verdict = j2.gate_bridge(
        "직전",
        "라벨",
        f"{RECAP} {BRIDGE}",
        FakeProvider(response=fail),
        turn_uid="X.BR.A01-A02",
        attempt=2,
    )
    assert verdict.turn_uid == "X.BR.A01-A02"
    assert verdict.attempt == 2


def test_failing_bridge_is_not_marked_verified():
    fail = json.dumps(
        {"verdict": "FAIL", "span": BRIDGE, "explanation": "x"}, ensure_ascii=False
    )
    script = assembled(2)
    report, _, _ = judge(script, gate=fail)
    marked = j2.mark_verified(script, report)
    assert marked.segments[1].turns[0].verified_by is None


def test_passing_bridge_records_who_verified_what():
    """한 턴 안에서 headline 은 J1, recap 은 J2다 (architecture.md 3장)."""
    script = assembled(2)
    report, _, _ = judge(script)
    intro = j2.mark_verified(script, report).segments[1].turns[0]

    assert intro.verified_by == "J2"
    assert intro.parts.recap.verified_by == "J2"
    assert intro.parts.bridge.verified_by == "J2"
    assert intro.parts.headline.verified_by == "J1"


# ── N — 자연스러움 ───────────────────────────────────────────────────


def test_naturalness_is_a_report_not_a_gate():
    low = json.dumps({"score": 1, "comment": "낭독처럼 들린다"}, ensure_ascii=False)
    report, _, _ = judge(assembled(2), naturalness=low)
    assert report.naturalness == 1
    assert report.passed(), "자연스러움으로 재시도 루프를 태우지 않는다"


def test_naturalness_prompt_says_not_to_check_facts():
    script = assembled(2)
    _, _, nat = judge(script)
    prompt = nat.calls[0].prompt
    assert "사실이 맞는지는 보지 마십시오" in prompt
    assert "앵커:" in prompt and "리포터:" in prompt


@pytest.mark.parametrize("raw", ['{"score": 9}', '{"score": "좋음"}', "{}"])
def test_out_of_range_score_is_dropped(raw: str):
    """읽을 수 없는 점수를 0이나 3으로 때우면 추세가 오염된다."""
    score, comment = j2.naturalness(assembled(2), FakeProvider(response=raw))
    assert score is None
    assert comment


def test_trend_row_pairs_naturalness_with_rework_counts():
    """리포트에 액션이 붙지 않으면 예쁜 로그일 뿐이다. 이 매핑이 액션이다."""
    report, _, _ = judge(assembled(2))
    report.j1_rewrites = 4
    report.bridge_retries = 1

    row = report.trend_row()
    assert row["naturalness"] == 3
    assert row["j1_rewrites"] == 4
    assert row["bridge_retries"] == 1


# ── C1 — 표현 반복 ───────────────────────────────────────────────────


def test_repeated_bridge_reaction_is_caught():
    """샘플 대본에서 `~라는 말씀이시군요`가 브릿지마다 반복된다."""
    repeated = j2.check_repetition(assembled(3))
    assert any(RECAP.split()[-1] in phrase for phrase, _ in repeated)
    assert all(count >= 2 for _, count in repeated)


def test_threshold_scales_with_segment_count():
    """설계값 3은 꼭지 8개를 전제한다. 꼭지 3개면 브릿지가 2개뿐이라 도달 불가다."""
    assert j2.repeat_threshold(8) == 3, "설계값을 재현한다"
    assert j2.repeat_threshold(3) == 2
    assert j2.repeat_threshold(2) == 2, "한 번은 반복이 아니다"


def test_fixed_threshold_would_never_fire_at_our_scale():
    """고정 3을 쓰면 브릿지 2개가 완전히 같아도 리포트가 비어 있다."""
    script = assembled(3)
    assert j2.check_repetition(script, threshold=3) == []
    assert j2.check_repetition(script) != []


def test_distinct_bridges_are_not_flagged():
    """브릿지마다 다른 표현을 쓰면 잡히지 않아야 한다. 아니면 리포트가 노이즈가 된다."""
    script = assembled(
        3,
        bridge_responses=[
            json.dumps(
                {"recap": "폭이 상당하다는 말씀이시군요.", "bridge": "이번에는 연구 성과입니다."},
                ensure_ascii=False,
            ),
            json.dumps(
                {"recap": "제도 취지를 잘 들었습니다.", "bridge": "한편 교내 축제 이야기입니다."},
                ensure_ascii=False,
            ),
        ],
    )
    assert j2.check_repetition(script) == []


def test_repetition_counts_segments_not_occurrences():
    """한 꼭지 안의 반복은 그 꼭지의 문제다. 꼭지를 넘는 것이 에피소드의 문제다."""
    twice = "같은 말을 두 번 반복하는 문장입니다. 같은 말을 두 번 반복하는 문장입니다."
    script = assembled(3, answers=[twice, ANSWERS[1], ANSWERS[2]])
    assert [p for p, _ in j2.check_repetition(script) if "같은 말을 두 번" in p] == []


def test_ngrams_are_word_based():
    """글자 단위로 세면 조사 차이까지 반복으로 잡힌다."""
    assert "가 나 다 라" in j2.ngrams("가 나 다 라 마")
    assert len(j2.ngrams("가 나 다")) == 0


# ── C2 — 길이 ────────────────────────────────────────────────────────


def test_segment_length_is_measured_against_the_budget():
    """고정 75초를 쓰지 않는다. 그 값은 5분 제품 전제라 폐기됐다 (docs/README.md 2번).

    길이를 위에서 주지 않고 팩트 밀도에서 유도하므로 기준도 예산이어야 한다.
    """
    script = assembled(2)
    findings = j2.check_length(script)
    detail = next(f.detail for f in findings if f.code == "SEGMENT_LENGTH")
    expected = budget.segment_chars(1, is_lead=True)
    assert f"예상 {expected}자" in detail


def test_a_segment_matching_its_budget_is_not_flagged():
    """팩트가 적어 짧게 나온 꼭지를 매번 때리면 그 리포트는 아무도 보지 않게 된다."""
    script = assembled(2)
    target = budget.segment_chars(1, is_lead=True)
    filler = "본문을 예산에 맞춰 길게 늘린 문장입니다. " * 20
    padded = []
    for index, segment in enumerate(script.segments):
        want = budget.segment_chars(segment.qa_pairs, is_lead=index == 0)
        current = sum(len(t.text) for t in segment.turns)
        answer = segment.turns[-1]
        turns = list(segment.turns)
        turns[-1] = answer.model_copy(
            update={"text": answer.text + filler[: max(0, want - current)]}
        )
        padded.append(segment.model_copy(update={"turns": turns}))
    script = script.model_copy(update={"segments": padded})

    assert target > 0
    assert [f for f in j2.check_length(script) if f.code == "SEGMENT_LENGTH"] == []


def test_episode_length_is_checked_against_the_target_window():
    script = assembled(2)
    findings = j2.check_length(script)
    assert "EPISODE_LENGTH" in {f.code for f in findings}
    lo, hi = budget.TARGET_SECONDS
    assert f"목표 {lo}~{hi}초" in next(
        f.detail for f in findings if f.code == "EPISODE_LENGTH"
    )


def test_length_findings_do_not_gate():
    report, _, _ = judge(assembled(2))
    assert {f.code for f in report.findings} & {"SEGMENT_LENGTH", "EPISODE_LENGTH"}
    assert report.passed()


# ── 리포트 ────────────────────────────────────────────────────────────


def test_summary_reads_cleanly():
    report, _, _ = judge(assembled(3))
    summary = report.summary()
    assert "브릿지 2개" in summary
    assert "자연스러움 3/5" in summary


def test_report_records_prompt_version():
    report, _, _ = judge(assembled(2))
    assert report.prompt_digest
    assert report.model == "fake-j2"


def test_naturalness_can_be_skipped():
    """브릿지 재시도 중에는 전체 점수를 다시 매길 필요가 없다."""
    gate = FakeProvider(response=GATE_PASS)
    report = j2.judge_episode(assembled(2), gate, with_naturalness=False)
    assert report.naturalness is None


@pytest.mark.parametrize("count", [1, 2, 3, 4])
def test_judges_at_every_episode_size(count: int):
    report, gate, _ = judge(assembled(count))
    assert len(report.bridges) == count - 1
    assert len(gate.calls) == count - 1
