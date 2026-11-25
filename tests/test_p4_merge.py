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
