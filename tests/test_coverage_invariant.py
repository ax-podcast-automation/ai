"""불변식 — 기사 N건 입력이면 꼭지 N건 출력 (설계안 §3, 계획 4-2).

검증 기준(J1)은 그대로 두고, 실패한 기사는 사실성이 코드로 보장되는 쪽(L3 원문 발췌)으로
물러난다. 이 테스트는 **모든 것이 실패하는** provider 로 그것을 확인한다 — 심판이 항상
반대해도, 작성자가 항상 한자를 흘려도, 응답이 JSON 이 아니어도, 호출이 죽어도.

입력은 `tests/fixtures/articles/` 실기사 4건이다 (보도자료형 2 · 취재형 2). 합성 기사가 아니다.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest
from adversarial import (
    MARKER,
    AlwaysAbstainingJudge,
    AlwaysObjectingJudge,
    HanjaWriter,
    MarkerJudge,
    MarkerWriter,
)

from ax_podcast.config import Config
from ax_podcast.contracts import Article, Manifest, Source
from ax_podcast.pipeline import ArticleRun, RunReport, produce_segments
from ax_podcast.providers import StageProviders
from ax_podcast.providers.fake import FakeProvider
from ax_podcast.providers.rehearsal import RehearsalProvider
from ax_podcast.run.store import ArtifactStore
from ax_podcast.stages.fallback import is_verbatim

FIXTURES = Path(__file__).parent / "fixtures" / "articles"
STEMS = ["vou_01_교육교부금", "vou_02_직무발명", "vou_03_종말시계", "vou_04_트로이카"]
BROADCAST = date(2026, 9, 29)


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    sources = tmp_path / "sources"
    sources.mkdir()
    for index, stem in enumerate(STEMS, start=1):
        (sources / f"s{index:02d}.txt").write_text(
            (FIXTURES / f"{stem}.txt").read_text(encoding="utf-8"), encoding="utf-8"
        )
    return tmp_path


def manifest_of(count: int) -> Manifest:
    return Manifest(
        episode_id="E20260929",
        broadcast_date=BROADCAST,
        sources=[
            Source(
                source_id=f"S{i:02d}",
                kind="text",
                order=i,
                storage_key=f"sources/s{i:02d}.txt",
            )
            for i in range(1, count + 1)
        ],
    )


def providers_with(**overrides) -> StageProviders:
    """리허설 배치 위에 적대적 provider 를 단계별로 꽂는다."""
    config = Config.load()
    mapping: dict = {stage: RehearsalProvider(f"r-{stage}") for stage in config.models}
    mapping.update(overrides)
    return StageProviders(mapping)


def produce(workspace: Path, count: int, providers: StageProviders) -> list[ArticleRun]:
    store = ArtifactStore(workspace / "runs", "r_invariant")
    return produce_segments(
        manifest_of(count), Config.load(), store, providers=providers, root=workspace
    )


def assert_every_article_is_an_excerpt(runs: list[ArticleRun], count: int) -> None:
    assert len(runs) == count
    assert [r.dropped_reason for r in runs] == [None] * count, "드롭 0"
    assert [r.level for r in runs] == ["L3"] * count
    for run in runs:
        assert run.segment.paragraphs, run.article_ref
        for turn in run.segment.paragraphs:
            assert (turn.origin, turn.verified_by) == ("P0", "code")
            assert turn.source_unit_ids


# ── 모든 것이 실패해도 N → N ───────────────────────────────────────────


@pytest.mark.parametrize("count", [1, 2, 3, 4])
def test_judge_that_always_objects_still_yields_n_segments(workspace: Path, count: int):
    runs = produce(workspace, count, providers_with(j1=AlwaysObjectingJudge()))
    assert_every_article_is_an_excerpt(runs, count)


@pytest.mark.parametrize("count", [1, 4])
def test_judge_that_always_abstains_still_yields_n_segments(workspace: Path, count: int):
    runs = produce(workspace, count, providers_with(j1=AlwaysAbstainingJudge()))
    assert_every_article_is_an_excerpt(runs, count)


@pytest.mark.parametrize("count", [1, 4])
def test_writer_that_always_breaks_the_code_gate_still_yields_n_segments(
    workspace: Path, count: int
):
    """한자는 코드가 잡는다. 정답이 결정론적인 것에 심판을 부르지 않는다 — J1 호출 0."""
    judge = AlwaysObjectingJudge()
    runs = produce(workspace, count, providers_with(p3=HanjaWriter(), j1=judge))
    assert_every_article_is_an_excerpt(runs, count)
    assert judge.calls == []
    assert all("코드 검사" in r.fallback_reason for r in runs)


def test_unparseable_writer_still_yields_n_segments(workspace: Path):
    runs = produce(workspace, 3, providers_with(p3=FakeProvider("garbage", response="JSON 아님")))
    assert_every_article_is_an_excerpt(runs, 3)
    assert all("LLM 경로 실패" in r.fallback_reason for r in runs)


def test_writer_outage_still_yields_n_segments(workspace: Path):
    down = FakeProvider("down", fail_times=10**6)
    runs = produce(workspace, 3, providers_with(p3=down))
    assert_every_article_is_an_excerpt(runs, 3)


def test_extractor_outage_still_yields_n_segments(workspace: Path):
    """P1 이 죽으면 카드가 없다. L3 는 P0 문장만 쓰므로 그래도 나간다 (계획 P6)."""
    writer, judge = RehearsalProvider("w"), AlwaysObjectingJudge()
    runs = produce(
        workspace, 3, providers_with(p1=FakeProvider("down", fail_times=10**6), p3=writer, j1=judge)
    )
    assert_every_article_is_an_excerpt(runs, 3)
    assert writer.calls == [] and judge.calls == [], "카드 없이 P3·J1 을 부르지 않는다"


def test_only_an_article_without_body_sentences_is_dropped(workspace: Path):
    """드롭은 L3 도 불가할 때만 — 쓸 수 있는 본문 문장이 0 일 때."""
    from ax_podcast.pipeline import load_articles

    loaded = [a for a, _ in load_articles(manifest_of(2), root=workspace)]
    empty = Article(article_ref="A03", source_id="S03", order=3, title="빈 기사", body="")
    store = ArtifactStore(workspace / "runs", "r_empty_body")
    runs = produce_segments(
        manifest_of(2),
        Config.load(),
        store,
        providers=providers_with(j1=AlwaysObjectingJudge()),
        articles=[*loaded, empty],
    )
    assert [r.passed for r in runs] == [True, True, False]
    assert "본문 문장이 없습니다" in runs[2].dropped_reason
    assert store.exists(*store.fallback("A03", "L3"))


# ── 비용 상한 ─────────────────────────────────────────────────────────


def test_ladder_attempts_are_bounded(workspace: Path):
    """초안 1 + 문단 재작성 최대 2. 같은 위반이 반복되면 그 전에 멈춘다."""
    writer = RehearsalProvider("w")
    runs = produce(workspace, 1, providers_with(p3=writer, j1=AlwaysObjectingJudge()))
    assert runs[0].level == "L3"
    assert 1 <= len(writer.calls) <= 3
    assert runs[0].attempts <= 3


def test_only_changed_paragraphs_are_rejudged(workspace: Path):
    """L1 은 지적된 문단만 다시 쓰고, J1 은 그 문단만 다시 본다. 통과한 문단은 표시가 남는다."""
    judge = MarkerJudge()
    runs = produce(workspace, 1, providers_with(p3=MarkerWriter(stubborn=False), j1=judge))
    paragraphs = [t.turn_uid for t in runs[0].segment.paragraphs]
    assert len(paragraphs) >= 2
    assert judge.judged == [*paragraphs, paragraphs[0]]


# ── 사다리의 각 칸 ─────────────────────────────────────────────────────


def test_clean_draft_is_l0(workspace: Path):
    runs = produce(workspace, 1, providers_with(j1=MarkerJudge()))
    assert runs[0].level == "L0"
    assert runs[0].fallback_reason is None


def test_fixed_paragraph_is_l1(workspace: Path):
    runs = produce(workspace, 1, providers_with(p3=MarkerWriter(stubborn=False), j1=MarkerJudge()))
    assert runs[0].level == "L1"
    assert all(MARKER not in t.text for t in runs[0].segment.paragraphs)
    assert {t.verified_by for t in runs[0].segment.paragraphs} == {"J1"}


def test_cut_sentence_is_l2(workspace: Path):
    """고쳐 써도 같은 문장이 남으면 그 문장만 지운다. 지운 뒤 J1 이 다시 봐서 통과했다."""
    runs = produce(workspace, 1, providers_with(p3=MarkerWriter(stubborn=True), j1=MarkerJudge()))
    run = runs[0]
    assert run.level == "L2"
    assert all(MARKER not in t.text for t in run.segment.paragraphs)
    assert {t.verified_by for t in run.segment.paragraphs} == {"J1"}
    assert {t.origin for t in run.segment.paragraphs} == {"P3"}


# ── L3 결과의 성질 ─────────────────────────────────────────────────────


def test_every_excerpt_sentence_is_verbatim(workspace: Path):
    """L3 의 사실성 보장은 이것 하나다 — 허용된 변형을 빼면 원문과 글자까지 같다."""
    runs = produce(workspace, 4, providers_with(j1=AlwaysObjectingJudge()))
    for run in runs:
        units = {u.unit_id: u.text for u in run.article.units}
        for turn in run.segment.paragraphs:
            from ax_podcast.stages.fallback import sentences

            parts = sentences(turn.text)
            assert len(parts) == len(turn.source_unit_ids), turn.turn_uid
            for sentence, uid in zip(parts, turn.source_unit_ids):
                assert is_verbatim(sentence, units[uid]), (uid, sentence)


def test_summary_line_counts_levels(workspace: Path):
    """설계안 §3-5 의 한 줄. 발표의 "기사 보존 100% (LLM X% · 원문 Y%)" 가 여기서 나온다."""
    runs = produce(workspace, 3, providers_with(j1=AlwaysObjectingJudge()))
    report = RunReport(run_id="r", episode_id="E", articles=runs)
    assert report.coverage_line() == "기사 3/3건 (L3 3)"

    mixed = produce(workspace, 2, providers_with(j1=MarkerJudge()))
    report = RunReport(run_id="r", episode_id="E", articles=[*mixed, runs[2]])
    assert report.coverage_line() == "기사 3/3건 (L0 2 · L3 1)"
