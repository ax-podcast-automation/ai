"""파이프라인 배선.

단계를 따로 테스트하면 각자 통과하면서 배관이 끊겨 있을 수 있다. 여기서는 실기사
3건으로 **끝까지** 돌려서 에피소드가 나오는지, 아티팩트가 떨어지는지를 본다.

낭독 전환 중이다 — 파이프라인이 단계별로 다시 연결되면서 테스트도 같이 돌아온다
(docs/pipeline/monologue_impl_plan.md P1).
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest

from ax_podcast.config import Config
from ax_podcast.contracts import Manifest, Source
from ax_podcast.pipeline import load_articles, run_episode
from ax_podcast.providers import StageProviders
from ax_podcast.run.store import ArtifactStore

FIXTURES = Path(__file__).parent / "fixtures" / "articles"
STEMS = ["vou_01_교육교부금", "vou_02_직무발명", "vou_04_트로이카"]
BROADCAST = date(2026, 9, 29)


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    """붙여넣은 본문이 `storage_key` 가 가리키는 파일에 있는 상태를 만든다."""
    sources = tmp_path / "sources"
    sources.mkdir()
    for index, stem in enumerate(STEMS, start=1):
        (sources / f"s{index:02d}.txt").write_text(
            (FIXTURES / f"{stem}.txt").read_text(encoding="utf-8"), encoding="utf-8"
        )
    return tmp_path


def manifest_of(count: int = 3) -> Manifest:
    return Manifest(
        episode_id="E20260929",
        broadcast_date=BROADCAST,
        sources=[
            Source(
                source_id=f"S{i:02d}",
                kind="text",
                order=i,
                filename=f"s{i:02d}.txt",
                storage_key=f"sources/s{i:02d}.txt",
            )
            for i in range(1, count + 1)
        ],
    )


def rehearsal(config: Config) -> StageProviders:
    return StageProviders({stage: f"rehearsal:r-{stage}" for stage in config.models})


def run(workspace: Path, *, count: int = 3, config: Config | None = None, **kw):
    config = config or Config.load()
    store = ArtifactStore(workspace / "runs", "r_test")
    script, report = run_episode(
        manifest_of(count),
        config,
        store,
        providers=rehearsal(config),
        root=workspace,
        **kw,
    )
    return script, report, store


# ── P0 — 입력 ─────────────────────────────────────────────────────────


def test_pasted_text_is_read_from_storage_key(workspace: Path):
    """붙여넣기 하나가 기사 하나이고, 첫 줄이 제목이다."""
    loaded = load_articles(manifest_of(), root=workspace)
    assert [a.article_ref for a, _ in loaded] == ["A01", "A02", "A03"]
    assert loaded[0][0].title.startswith("55년 만에")
    assert loaded[0][0].units


def test_user_order_is_kept(workspace: Path):
    manifest = manifest_of()
    manifest.sources[0].order = 3
    manifest.sources[2].order = 1
    loaded = load_articles(manifest, root=workspace)
    assert [a.source_id for a, _ in loaded] == ["S03", "S02", "S01"]


def test_missing_sources_stops_without_crashing(workspace: Path):
    config = Config.load()
    store = ArtifactStore(workspace / "runs", "r_empty")
    script, report = run_episode(
        Manifest(episode_id="E1", broadcast_date=BROADCAST),
        config,
        store,
        providers=rehearsal(config),
        root=workspace,
    )
    assert not report.passed()
    assert "읽을 자료가 없습니다" in report.stopped_reason
    assert script.segments == []


# ── 지금 연결된 범위 ───────────────────────────────────────────────────


def test_three_real_articles_get_a_segment_each(workspace: Path):
    """입력 N건 → 꼭지 N건. 리허설은 카드 문장을 그대로 쓰므로 전부 초안(L0)에서 통과한다."""
    _, report, store = run(workspace)
    assert [a.article_ref for a in report.articles] == ["A01", "A02", "A03"]
    assert [a.level for a in report.articles] == ["L0", "L0", "L0"]
    for ref in ("A01", "A02", "A03"):
        assert store.exists("p2", "outline", f"{ref}.json")
        assert store.exists(*store.script(ref))
        assert store.exists("p2", "coverage", f"{ref}.json")


def test_every_paragraph_is_judged_and_marked(workspace: Path):
    """J1 을 통과한 문단에만 표시가 붙는다. 조립 뒤 미검증 문단이 없어야 한다는 검사의 근거다."""
    _, report, _ = run(workspace)
    for article in report.kept:
        assert {t.verified_by for t in article.segment.turns} == {"J1"}


def test_j1_attempts_are_kept_per_attempt(workspace: Path):
    """j1/{ref}/attempt_{n}.json 이 캘리브레이션 라벨링 대상이다."""
    _, _, store = run(workspace)
    assert store.exists(*store.j1_attempt("A01", 1))


def test_check_findings_are_written_for_every_attempt(workspace: Path):
    """폴백으로 간 꼭지는 왜 갔는지 이 파일이 말해준다."""
    _, _, store = run(workspace)
    findings = store.read_json(*store.script_checks("A01", 1))
    assert findings["passed"] is True
    assert {"hard", "soft"} <= set(findings)


def test_meta_records_models_and_prompt_versions(workspace: Path):
    _, report, store = run(workspace)
    meta = store.read_json("meta.json")
    hashes = meta["stage_versions"]["prompt_hashes"]
    assert {"p1", "p2b", "p3", "j1"} <= set(hashes)
    assert "p4b_model" not in meta["stage_versions"]


def test_unconnected_stages_say_so(workspace: Path):
    """다음 단계가 없다는 것을 조용히 넘기지 않는다."""
    _, report, store = run(workspace)
    assert not report.passed()
    assert "아직 연결되지 않았습니다" in report.stopped_reason
    assert store.exists("meta.json")


def test_generator_and_judge_must_differ(workspace: Path):
    """같으면 검출률이 "판정이 정확하다"가 아니라 "자기편을 들었다"를 재는 숫자가 된다."""
    config = Config.load()
    store = ArtifactStore(workspace / "runs", "r_same")
    same = StageProviders({stage: "fake:one-model" for stage in config.models})
    with pytest.raises(ValueError, match="self-enhancement"):
        run_episode(manifest_of(), config, store, providers=same, root=workspace)


def test_default_config_passes_the_distinctness_check():
    """presets/default.yaml 의 배치가 조건을 만족해야 한다."""
    from ax_podcast.pipeline import DISTINCT_PAIRS

    providers = StageProviders(Config.load().models)
    for generator, judge in DISTINCT_PAIRS:
        providers.assert_distinct(generator, judge)
