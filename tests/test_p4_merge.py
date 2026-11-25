"""P4 — 병합 · 조립.

가장 중요한 검사는 **기사 문단이 바뀌지 않았음을 코드로 증명하는 것**이다.
바뀌면 J1 통과 사실과 L3 원문 대조가 병합 후에 무효가 된다. "건드리지 않는다"가
약속일 뿐이면 리팩터링에서 깨지고, 깨진 것을 아무도 모른다.
"""

from __future__ import annotations

from ax_podcast.contracts import Article, Segment, Turn
from ax_podcast.stages import p4_merge as p4

LEAD = "지방교육재정교부금의 내국세 연동 방식이 55년 만에 폐지됩니다."
DETAIL = "1972년 도입 이후 교부금은 내국세의 20.7%를 재원으로 배분해 왔습니다."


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
                turn_uid=f"{ref}.P{i:02d}",
                article_ref=ref,
                role="NEWS",
                origin="P3",
                verified_by=mark,
                text=text,
                fact_ids=[f"{ref}.F01"],
            )
            for i, text in enumerate((LEAD, DETAIL), start=1)
        ],
    )


def episode(count: int = 2, labels: list[str] | None = None):
    labels = labels or ["교육교부금", "직무발명제도", "트로이카", "종말시계", "요소수", "교부금"]
    arts = [article(i) for i in range(1, count + 1)]
    segs = [segment(i, labels[i - 1]) for i in range(1, count + 1)]
    return arts, segs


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
    """재정렬로 id 가 바뀌면 재시도 이력과 사람 라벨이 어긋난다."""
    arts, segs = episode(2)
    merged, _ = p4.merge(list(reversed(arts)), list(reversed(segs)), episode_id="E1")
    assert [t.turn_uid for t in merged.segments[0].turns] == ["A01.P01", "A01.P02"]


def test_dropped_article_is_excluded_and_recorded():
    """드롭은 L3 까지 실패했을 때만 생긴다. 생기면 기록이 남아야 한다."""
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


# ── P4b 조립 — 고정 문구 ───────────────────────────────────────────────

import textwrap
from datetime import date

import pytest

from ax_podcast.config import Config, StationConfig, TransitionConfig

BROADCAST = date(2026, 11, 26)

#: 방송국 멘트처럼 길고 쉼표·마침표가 섞인 문구. 글자 그대로 나가야 한다.
OPENING = "안녕하세요. 가상 방송국 아나운서입니다. 바쁜 일상 속 교내 소식, 지금부터 살펴보겠습니다."
CLOSING = "지금까지 가상 방송국이었습니다. {중괄호}가 있어도 깨지지 않아야 합니다."


def station() -> StationConfig:
    return StationConfig(
        opening=[OPENING],
        closing=[CLOSING],
        transitions=TransitionConfig(first="첫 소식.", middle="다음.", last="끝 소식."),
    )


def assembled(count: int = 3, *, st: StationConfig | None = None):
    arts, segs = episode(count)
    merged, _ = p4.merge(arts, segs, episode_id="E1", run_id="r1")
    return p4.assemble(merged, st or station(), "둥실둥실", BROADCAST)


def test_opening_is_the_station_text_verbatim():
    script, _ = assembled()
    assert [t.text for t in script.opening] == [OPENING]


def test_closing_is_the_station_text_verbatim():
    script, _ = assembled()
    assert [t.text for t in script.closing] == [CLOSING]


def test_placeholders_are_filled_by_code():
    st = StationConfig(opening=["{program}, {date}입니다."], closing=["{program}였습니다."])
    script, _ = assembled(st=st)
    assert script.opening[0].text == "둥실둥실, 2026년 11월 26일 목요일입니다."


@pytest.mark.parametrize(
    ("count", "expected"),
    [
        (1, [None]),
        (2, ["첫 소식.", "끝 소식."]),
        (3, ["첫 소식.", "다음.", "끝 소식."]),
        (5, ["첫 소식.", "다음.", "다음.", "다음.", "끝 소식."]),
    ],
)
def test_transitions_by_article_count(count: int, expected: list):
    """1건이면 전환 멘트 없음, 2건이면 첫 번째·마지막 (설계안 §2-2)."""
    script, report = assembled(count)
    got = [
        next((t.text for t in s.turns if t.role == "TRANSITION"), None) for s in script.segments
    ]
    assert got == expected
    assert report.transitions == sum(1 for e in expected if e)


def test_transitions_are_template_and_verified_by_code():
    script, _ = assembled()
    for segment in script.segments:
        first = segment.turns[0]
        assert (first.role, first.origin, first.verified_by) == ("TRANSITION", "template", "code")
        assert first.turn_uid == f"X.TR.{segment.article_ref}"


def test_default_transition_text_comes_from_the_preset():
    """문구는 전부 config. 코드에 박힌 문구가 없다."""
    t = Config.load().station.transitions
    assert (t.first, t.middle, t.last) == ("첫 번째 소식입니다.", "다음 소식입니다.", "마지막 소식입니다.")


def test_news_text_is_byte_identical_after_assembly():
    arts, segs = episode(3)
    merged, _ = p4.merge(arts, segs, episode_id="E1")
    script, report = p4.assemble(merged, station(), "둥실둥실", BROADCAST)
    before = [t.text for s in merged.segments for t in s.turns]
    after = [t.text for s in script.segments for t in s.turns if t.role == "NEWS"]
    assert before == after
    assert report.passed(), report.summary()


def test_mutated_news_text_stops_the_build():
    """"건드리지 않는다"가 약속이 아니라 검사여야 한다. 한 글자만 바뀌어도 잡는다."""
    arts, segs = episode(2)
    merged, _ = p4.merge(arts, segs, episode_id="E1")
    before = {t.turn_uid: p4._news_texts(t) for s in merged.segments for t in s.turns}
    script, _ = p4.assemble(merged, station(), "둥실둥실", BROADCAST)

    first = script.segments[0]
    turns = [
        t.model_copy(update={"text": t.text + "!"}) if t.turn_uid == "A01.P01" else t
        for t in first.turns
    ]
    tampered = script.model_copy(
        update={"segments": [first.model_copy(update={"turns": turns}), *script.segments[1:]]}
    )
    assert "P3_TEXT_MUTATED" in {f.code for f in p4._check_integrity(tampered, before)}
    assert p4._check_integrity(script, before) == []


def test_unverified_paragraph_stops_the_build():
    """조립 뒤 아무도 통과시키지 않은 턴이 있으면 멈춘다."""
    arts = [article(1)]
    merged, _ = p4.merge(arts, [segment(1, verified=False)], episode_id="E1")
    _, report = p4.assemble(merged, station(), "둥실둥실", BROADCAST)
    assert "UNVERIFIED_TURN" in {f.code for f in report.fatal}


def test_l3_segments_are_assembled_like_any_other():
    arts, segs = episode(2)
    segs[1] = segs[1].model_copy(
        update={
            "level": "L3",
            "turns": [
                t.model_copy(update={"origin": "P0", "verified_by": "code"}) for t in segs[1].turns
            ],
        }
    )
    merged, _ = p4.merge(arts, segs, episode_id="E1")
    script, report = p4.assemble(merged, station(), "둥실둥실", BROADCAST)
    assert report.passed()
    assert script.segments[1].level == "L3"


@pytest.mark.parametrize("count", range(1, 7))
def test_episode_builds_at_every_size(count: int):
    script, report = assembled(count)
    assert report.passed(), report.summary()
    assert len(script.segments) == count
    assert script.unverified() == []


def test_station_file_overrides_the_preset(tmp_path, monkeypatch):
    """방송국 실제 멘트는 레포 밖 파일에서 읽는다 (계획 P7)."""
    path = tmp_path / "station.yaml"
    path.write_text(
        textwrap.dedent(
            f"""\
            station:
              opening:
                - "{OPENING}"
              closing: "짧은 클로징입니다."
            """
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("AX_STATION", str(path))
    st = Config.load().station
    assert st.opening == [OPENING]
    assert st.closing == ["짧은 클로징입니다."]
    assert st.transitions.first == "첫 번째 소식입니다."
