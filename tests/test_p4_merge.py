"""P4 — 병합 · 브릿지 · 조립.

가장 중요한 검사는 **P3 텍스트가 바뀌지 않았음을 코드로 증명하는 것**이다.
바뀌면 J1 통과 사실이 병합 후에 무효가 된다. "건드리지 않는다"가 약속일 뿐이면
리팩터링에서 깨지고, 깨진 것을 아무도 모른다.

P4b는 닫힌 세계가 입력에서 잘린 자리다. 다음 기사 본문을 주지 않으므로 기사 간
종합이 프롬프트의 성실성이 아니라 구조로 불가능해진다.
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
from ax_podcast.providers.fake import FakeProvider
from ax_podcast.stages import p4_merge as p4

BROADCAST = date(2026, 9, 29)

HEADLINE = "지방교육재정교부금의 내국세 연동 방식이 55년 만에 폐지됩니다."
QUESTION = "구체적으로 어떤 내용입니까?"
ANSWER = "1972년 도입 이후 교부금은 내국세의 20.7%를 재원으로 배분해 왔습니다."
BRIDGE_JSON = json.dumps(
    {
        "recap": "개편의 폭이 상당하다는 말씀이시군요.",
        "bridge": "한편 직무발명제도 소식도 들어와 있습니다.",
        "relation": "shift",
    },
    ensure_ascii=False,
)


def article(n: int) -> Article:
    return Article(
        article_ref=f"A{n:02d}", source_id=f"S{n:02d}", order=n, title=f"제목{n}", body="본문"
    )


def segment(n: int, label: str = "교육교부금", *, verified: bool = True) -> Segment:
    ref = f"A{n:02d}"
    mark = "J1" if verified else None
    return Segment(
        segment_id=f"S{n:02d}",
        article_ref=ref,
        order=n,
        topic_label=label,
        turns=[
            Turn(
                turn_uid=f"{ref}.T001",
                article_ref=ref,
                speaker="ANCHOR",
                role="LEAD_Q",
                origin="P3",
                verified_by=mark,
                text="",
                parts=BridgeParts(
                    headline=Part(
                        text=HEADLINE, origin="P3", verified_by=mark, fact_ids=[f"{ref}.F01"]
                    ),
                    question=Part(text=QUESTION, origin="P3", verified_by=mark),
                ),
            ),
            Turn(
                turn_uid=f"{ref}.T002",
                article_ref=ref,
                speaker="REPORTER",
                role="ANSWER",
                origin="P3",
                verified_by=mark,
                text=ANSWER,
                fact_ids=[f"{ref}.F01"],
            ),
        ],
    )


def episode(count: int = 2, labels: list[str] | None = None):
    labels = labels or ["교육교부금", "직무발명제도", "트로이카", "종말시계"]
    arts = [article(i) for i in range(1, count + 1)]
    segs = [segment(i, labels[i - 1]) for i in range(1, count + 1)]
    return arts, segs


def build(count: int = 2, *, bridge_json: str = BRIDGE_JSON):
    arts, segs = episode(count)
    merged, merge_report = p4.merge(arts, segs, episode_id="E1", run_id="r1")
    slots, keys = p4.make_bridges(merged, FakeProvider(model="fake-p4b", response=bridge_json))
    final, report = p4.assemble(merged, "둥실둥실", BROADCAST, bridges=slots)
    return final, report, merge_report, slots, keys


# ── P4a 병합 ──────────────────────────────────────────────────────────


def test_segments_follow_the_user_order():
    """순서는 사용자가 순서 설정 화면에서 정한다."""
    arts, segs = episode(3)
    arts[0] = arts[0].model_copy(update={"order": 3})
    arts[2] = arts[2].model_copy(update={"order": 1})

    merged, report = p4.merge(arts, list(reversed(segs)), episode_id="E1")
    assert report.order == ["A03", "A02", "A01"]
    assert [s.order for s in merged.segments] == [1, 2, 3]


def test_turn_uids_are_not_renumbered():
    """재정렬하면 J2가 FAIL시킨 브릿지가 다른 id를 갖게 되어 이력이 어긋난다."""
    arts, segs = episode(2)
    merged, _ = p4.merge(list(reversed(arts)), list(reversed(segs)), episode_id="E1")
    assert [t.turn_uid for t in merged.segments[0].turns] == ["A01.T001", "A01.T002"]


def test_dropped_article_is_excluded_and_recorded():
    """기사 드롭은 브릿지 생성 **전에** 확정돼야 한다.

    드롭 전에 브릿지를 만들면 존재하지 않는 기사를 가리킨다.
    """
    arts, segs = episode(3)
    merged, report = p4.merge(arts, segs, episode_id="E1", drop=["A02"])
    assert report.order == ["A01", "A03"]
    assert report.dropped == ["A02"]
    assert len(merged.segments) == 2


def test_dropping_everything_stops_the_episode():
    arts, segs = episode(2)
    _, report = p4.merge(arts, segs, episode_id="E1", drop=["A01", "A02"])
    assert "TOO_FEW_SEGMENTS" in {f.code for f in report.findings}
    assert not report.passed()


def test_missing_article_is_reported():
    _, report = p4.merge([], [segment(1)], episode_id="E1")
    assert "ARTICLE_NOT_FOUND" in {f.code for f in report.findings}


# ── P4b 브릿지 — 닫힌 세계가 입력에서 잘린다 ─────────────────────────


def test_bridge_prompt_has_only_two_inputs():
    """다음 기사 본문을 주지 않는다. 보면 요약하려 들고, 요약하면 근거 없는 진술이 나온다."""
    provider = FakeProvider(response=BRIDGE_JSON)
    p4.make_bridge(ANSWER, "직무발명제도", provider, from_ref="A01", to_ref="A02")

    prompt = provider.calls[0].prompt
    assert ANSWER in prompt, "직전 리포터 발언"
    assert "직무발명제도" in prompt, "다음 기사의 이름"
    # 다음 기사의 내용은 어디에도 없어야 한다. make_bridge 는 본문을 받을 인자가 없다.
    assert "지식재산처" not in prompt
    assert "절차를 간소화" not in prompt
    import inspect

    assert "body" not in inspect.signature(p4.make_bridge).parameters, (
        "본문을 넘길 자리가 있으면 언젠가 넘긴다. 프롬프트가 아니라 시그니처가 막아야 한다"
    )


def test_bridge_uid_is_keyed_by_the_article_pair():
    """순서가 바뀌면 id가 자동으로 달라져 잘못된 캐시 재사용이 구조적으로 막힌다."""
    assert p4.bridge_uid("A01", "A03") == "X.BR.A01-A03"
    slot = p4.make_bridge(ANSWER, "직무발명제도", FakeProvider(response=BRIDGE_JSON),
                          from_ref="A01", to_ref="A02")
    assert slot.turn_uid == "X.BR.A01-A02"


def test_bridge_count_is_n_minus_one():
    _, report, _, slots, _ = build(3)
    assert len(slots) == 2
    assert report.bridges == 2


def test_single_segment_has_no_bridge():
    final, report, _, slots, _ = build(1)
    assert slots == {}
    assert report.bridges == 0
    assert report.passed()


def test_wrong_bridge_count_stops_the_build():
    arts, segs = episode(3)
    merged, _ = p4.merge(arts, segs, episode_id="E1")
    _, report = p4.assemble(merged, "둥실둥실", BROADCAST, bridges={})
    assert "BRIDGE_COUNT" in {f.code for f in report.fatal}
    assert not report.passed()


def test_bridge_ending_in_a_question_is_caught():
    """질문은 다음 발화(③④, P3 소관)가 담당한다. 역할이 겹치면 안 된다."""
    bad = json.dumps({"recap": "그렇군요.", "bridge": "다음 소식은 무엇일까요?"}, ensure_ascii=False)
    slot = p4.make_bridge(ANSWER, "직무발명제도", FakeProvider(response=bad),
                          from_ref="A01", to_ref="A02")
    assert "BRIDGE_ENDS_QUESTION" in {f.code for f in slot.findings}


def test_causal_bridge_is_caught():
    """원문에 없는 연결 논리를 앵커가 만드는 것은 미묘한 조작이다 (레퍼런스 A-3)."""
    bad = json.dumps(
        {"recap": "그렇군요.", "bridge": "이런 변화 때문에 다음 문제가 생겼습니다."}, ensure_ascii=False
    )
    slot = p4.make_bridge(ANSWER, "직무발명제도", FakeProvider(response=bad),
                          from_ref="A01", to_ref="A02")
    assert "BRIDGE_CAUSAL" in {f.code for f in slot.findings}


def test_hanja_in_a_bridge_stops_the_build():
    bad = json.dumps({"recap": "그렇군요.", "bridge": "當局의 다음 소식입니다."}, ensure_ascii=False)
    slot = p4.make_bridge(ANSWER, "직무발명제도", FakeProvider(response=bad),
                          from_ref="A01", to_ref="A02")
    assert "CHARSET_HANJA" in {f.code for f in slot.findings}
    assert "CHARSET_HANJA" in p4.FATAL_CODES


def test_missing_label_mention_is_only_a_report():
    """라벨 단어가 안 보여도 자연스러운 연결이 있을 수 있다."""
    vague = json.dumps({"recap": "그렇군요.", "bridge": "한편 다른 소식입니다."}, ensure_ascii=False)
    slot = p4.make_bridge(ANSWER, "직무발명제도", FakeProvider(response=vague),
                          from_ref="A01", to_ref="A02")
    assert "BRIDGE_LABEL_MISSING" in {f.code for f in slot.findings}
    assert "BRIDGE_LABEL_MISSING" not in p4.FATAL_CODES


def test_empty_bridge_falls_back_without_stopping():
    """3회를 넘기면 최소 형태로 둔다. 파이프라인을 멈추지 않는다."""
    slot = p4.make_bridge(ANSWER, "직무발명제도", FakeProvider(response="{}"),
                          from_ref="A01", to_ref="A02")
    assert slot.bridge == p4.FALLBACK_BRIDGE
    assert slot.fallback


def test_fallback_slot_is_reported_in_assembly():
    final, report, _, _, _ = build(2, bridge_json="{}")
    assert report.fallback_bridges == ["X.BR.A01-A02"]
    assert report.passed(), "폴백은 중단 사유가 아니다"


def test_invalid_relation_falls_back_to_shift():
    bad = json.dumps({"recap": "그렇군요.", "bridge": "한편 소식입니다.", "relation": "cause"},
                     ensure_ascii=False)
    slot = p4.make_bridge(ANSWER, "x", FakeProvider(response=bad), from_ref="A01", to_ref="A02")
    assert slot.relation == "shift", "인과 관계는 의도적으로 없다"


def test_unchanged_bridges_are_not_regenerated():
    """J2 재시도에서 바뀌지 않은 브릿지는 재호출하지 않는다. 슬롯이 독립이라 공짜다."""
    arts, segs = episode(3)
    merged, _ = p4.merge(arts, segs, episode_id="E1")

    first = FakeProvider(response=BRIDGE_JSON)
    slots, keys = p4.make_bridges(merged, first)
    assert len(first.calls) == 2

    second = FakeProvider(response=BRIDGE_JSON)
    reuse = {key: slots[ref] for key, ref in keys.items()}
    p4.make_bridges(merged, second, reuse=reuse)
    assert second.calls == [], "내용이 같으면 호출하지 않는다"


def test_cache_key_changes_when_the_previous_turn_changes():
    a = p4.bridge_cache_key("직전 발언", "라벨")
    assert a != p4.bridge_cache_key("바뀐 발언", "라벨")
    assert a != p4.bridge_cache_key("직전 발언", "다른 라벨")


def test_last_reporter_text_is_the_closed_world_for_recap():
    seg = segment(1)
    assert p4.last_reporter_text(seg) == ANSWER


# ── P4c 조립 ──────────────────────────────────────────────────────────


def test_p3_text_is_byte_identical_after_assembly():
    """이 검사가 없으면 "건드리지 않는다"가 약속일 뿐이고, 약속은 리팩터링에서 깨진다."""
    final, report, _, _, _ = build(2)
    assert report.passed()

    for seg in final.segments:
        intro = seg.turns[0]
        assert intro.parts.headline.text == HEADLINE
        assert intro.parts.question.text == QUESTION
        assert seg.turns[1].text == ANSWER


def test_mutated_p3_text_stops_the_build():
    arts, segs = episode(2)
    merged, _ = p4.merge(arts, segs, episode_id="E1")
    slots, _ = p4.make_bridges(merged, FakeProvider(response=BRIDGE_JSON))

    # 조립 도중에 P3 텍스트가 바뀐 상황을 만든다.
    original = p4.compose_bridge_text

    def tampering(parts, *, lead_last=False):
        parts.headline.text = parts.headline.text.replace("55년", "50년")
        return original(parts, lead_last=lead_last)

    p4.compose_bridge_text = tampering
    try:
        _, report = p4.assemble(merged, "둥실둥실", BROADCAST, bridges=slots)
    finally:
        p4.compose_bridge_text = original

    assert "P3_TEXT_MUTATED" in {f.code for f in report.fatal}
    assert not report.passed()


def test_opening_and_closing_are_templates():
    final, _, _, _, _ = build(2)
    assert [t.turn_uid for t in final.opening] == ["X.OPEN.1", "X.OPEN.2"]
    assert [t.turn_uid for t in final.closing] == ["X.CLOSE.1", "X.CLOSE.2", "X.CLOSE.3"]
    assert all(t.origin == "template" and t.verified_by == "code" for t in final.opening)
    assert all(t.origin == "template" and t.verified_by == "code" for t in final.closing)


def test_broadcast_date_is_generated_by_code():
    """날짜를 LLM이 만들면 틀려도 아무도 모른다."""
    final, _, _, _, _ = build(2)
    assert "2026년 9월 29일 화요일입니다" in final.opening[0].text
    assert "둥실둥실" in final.opening[0].text
    assert "둥실둥실" in final.closing[2].text


def test_first_segment_gets_the_lead_first_prefix():
    """접두 문자열이고 독립 턴이 아니다 (5/5편 동일)."""
    final, _, _, _, _ = build(2)
    intro = final.segments[0].turns[0]
    assert intro.text.startswith(p4.LEAD_FIRST)
    assert intro.role == "LEAD_Q"
    assert intro.parts.recap is None and intro.parts.bridge is None


def test_later_segments_become_bridge_q():
    final, _, _, _, _ = build(2)
    intro = final.segments[1].turns[0]
    assert intro.role == "BRIDGE_Q"
    assert intro.parts.recap.origin == "P4b"
    assert intro.parts.bridge.origin == "P4b"
    assert intro.parts.relation == "shift"


def test_last_segment_gets_the_last_news_phrase():
    """레퍼런스 5/5편에 있다. 코드로 넣는다."""
    final, report, _, _, _ = build(3)
    last = final.segments[-1].turns[0]
    assert p4.LEAD_LAST in last.text
    assert report.lead_last_inserted
    # 리액션과 연결 사이에 들어간다 (8.2).
    assert last.text.index("말씀이시군요") < last.text.index(p4.LEAD_LAST)
    assert last.text.index(p4.LEAD_LAST) < last.text.index("한편")


def test_single_segment_episode_reports_the_missing_phrase():
    """꼭지가 하나면 넣을 브릿지가 없다. 조용히 빠뜨리지 않는다."""
    _, report, _, _, _ = build(1)
    assert "LEAD_LAST_SKIPPED" in {f.code for f in report.soft}
    assert report.passed()


def test_text_is_composed_by_code_from_parts():
    """LLM이 최종 문자열을 만들면 구조 검증과 실제 문장이 어긋난다."""
    final, _, _, _, _ = build(2)
    intro = final.segments[1].turns[0]
    for part in (intro.parts.recap, intro.parts.bridge, intro.parts.headline, intro.parts.question):
        assert part.text in intro.text


def test_speakers_alternate_across_the_whole_episode():
    """브릿지를 턴으로 두지 않고 part로 합쳤으므로 같은 화자가 연속하는 자리가 없다."""
    final, report, _, _, _ = build(3)
    speakers = [t.speaker for t in final.all_turns()]
    assert all(a != b for a, b in zip(speakers, speakers[1:])), speakers
    assert "SPEAKER_ORDER" not in {f.code for f in report.findings}


def test_speaker_run_is_caught():
    arts, segs = episode(1)
    segs[0].turns.append(
        Turn(
            turn_uid="A01.T003",
            article_ref="A01",
            speaker="REPORTER",
            role="ANSWER",
            origin="P3",
            text="연속된 리포터 발화입니다.",
        )
    )
    merged, _ = p4.merge(arts, segs, episode_id="E1")
    _, report = p4.assemble(merged, "둥실둥실", BROADCAST, bridges={})
    assert "SPEAKER_ORDER" in {f.code for f in report.fatal}


def test_render_groups_match_turns_when_speakers_alternate():
    final, _, _, _, _ = build(2)
    groups = p4.render_groups(final)
    assert len(groups) == len(final.all_turns())
    assert all(len(g) == 1 for g in groups)


def test_render_groups_merge_a_speaker_run():
    """쪼개서 생성하면 흐름이 끊긴다. 한 묶음을 통째로 TTS에 넘긴다."""
    script = EpisodeScript(
        episode_id="E1",
        run_id="r1",
        opening=[
            Turn(turn_uid="X.1", speaker="ANCHOR", role="OPENING", origin="template", text="하나."),
            Turn(turn_uid="X.2", speaker="ANCHOR", role="OPENING", origin="template", text="둘."),
            Turn(turn_uid="X.3", speaker="REPORTER", role="OPENING", origin="template", text="셋."),
        ],
    )
    groups = p4.render_groups(script)
    assert [len(g) for g in groups] == [2, 1]


def test_assembled_length_is_a_report_not_a_gate():
    """레퍼런스 측정치는 도달하고 싶은 형태이지 맞춰야 하는 규격이 아니다."""
    assert "ASSEMBLED_LENGTH" not in p4.FATAL_CODES
    _, report, _, _, _ = build(2)
    assert report.passed()


def test_report_counts_turns_and_chars():
    _, report, _, _, _ = build(3)
    assert report.turns == 2 + 3 * 2 + 3
    assert report.chars > 0
    assert "브릿지 2개" in report.summary()


# ── compose_bridge_text ───────────────────────────────────────────────


def parts_of(*, recap: str | None = "리액션.", bridge: str | None = "연결.") -> BridgeParts:
    return BridgeParts(
        recap=Part(text=recap, origin="P4b") if recap else None,
        bridge=Part(text=bridge, origin="P4b") if bridge else None,
        headline=Part(text="헤드라인.", origin="P3", fact_ids=["A01.F01"]),
        question=Part(text="질문입니까?", origin="P3"),
    )


def test_compose_order_is_recap_bridge_headline_question():
    assert p4.compose_bridge_text(parts_of()) == "리액션. 연결. 헤드라인. 질문입니까?"


def test_compose_skips_missing_parts():
    assert p4.compose_bridge_text(parts_of(recap=None, bridge=None)) == "헤드라인. 질문입니까?"


def test_compose_inserts_lead_last_between_recap_and_bridge():
    text = p4.compose_bridge_text(parts_of(), lead_last=True)
    assert text == f"리액션. {p4.LEAD_LAST} 연결. 헤드라인. 질문입니까?"


@pytest.mark.parametrize("count", [1, 2, 3, 4])
def test_episode_builds_at_every_size(count: int):
    """자료 수가 3~6건으로 바뀐다. 어느 크기에서도 멈추지 않아야 한다."""
    final, report, _, _, _ = build(count)
    assert report.passed(), report.summary()
    assert len(final.segments) == count
    assert report.bridges == count - 1
