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


# ── 끝까지 ────────────────────────────────────────────────────────────


def test_three_real_articles_become_an_episode(workspace: Path):
    script, report, _ = run(workspace)
    assert report.passed(), report.summary()
    assert len(script.segments) == 3
    assert report.summary().startswith("기사 3/3건 (L0 3)")


def test_announcer_is_the_only_speaker(workspace: Path):
    script, _, _ = run(workspace)
    assert {t.speaker for t in script.all_turns()} == {"ANNOUNCER"}


def test_episode_reads_as_broadcast(workspace: Path):
    """오프닝 → 첫 번째 / 다음 / 마지막 소식 → 클로징. 문구는 전부 config 다."""
    script, _, _ = run(workspace)
    transitions = [s.turns[0].text for s in script.segments]
    assert transitions == ["첫 번째 소식입니다.", "다음 소식입니다.", "마지막 소식입니다."]
    assert "이천이십육년 구월 이십구일 화요일" in script.opening[0].text, "날짜를 코드가 읽기까지 만든다"
    assert script.closing[-1].text.startswith("지금까지 둥실둥실이었습니다")


def test_everything_is_verified_or_template(workspace: Path):
    """아무도 보지 않은 문장이 방송에 나가면 안 된다."""
    script, _, _ = run(workspace)
    assert script.unverified() == []
    for turn in script.all_turns():
        assert turn.verified_by in {"J1", "code"}, (turn.turn_uid, turn.verified_by)


def test_every_article_reaches_the_episode_even_if_the_judge_always_objects(workspace: Path):
    """에피소드 단위 불변식 — 심판이 전부 반대해도 3건이 원문 발췌로 방송에 나간다."""
    from adversarial import AlwaysObjectingJudge

    config = Config.load()
    providers = StageProviders(
        {**{st: f"rehearsal:r-{st}" for st in config.models}, "j1": AlwaysObjectingJudge()}
    )
    store = ArtifactStore(workspace / "runs", "r_objects")
    script, report = run_episode(
        manifest_of(3), config, store, providers=providers, root=workspace
    )
    assert report.passed(), report.summary()
    assert report.summary().startswith("기사 3/3건 (L3 3)")
    assert [s.level for s in script.segments] == ["L3", "L3", "L3"]
    assert script.unverified() == []


def test_numbers_are_normalized_for_tts(workspace: Path):
    """P5a 를 거친 대본이 나와야 소리로 들어볼 수 있다."""
    script, _, _ = run(workspace)
    body = " ".join(t.text for t in script.all_turns())
    assert "55년" not in body and "오십오년" in body
    assert "%" not in body


def test_episode_length_lands_near_the_target(workspace: Path):
    """길이는 목표가 아니라 결과값이다. 2~3분 창 근처인지만 본다."""
    _, report, _ = run(workspace)
    assert 90 <= report.plan.seconds <= 240, report.plan.human_duration()


def test_single_article_episode_works(workspace: Path):
    """자료가 1건이어도 멈추지 않는다. 전환 멘트가 없다."""
    script, report, _ = run(workspace, count=1)
    assert report.passed()
    assert len(script.segments) == 1
    assert report.assemble_report.transitions == 0
    assert all(t.role != "TRANSITION" for t in script.all_turns())


# ── 아티팩트 ──────────────────────────────────────────────────────────


def test_every_stage_leaves_an_artifact(workspace: Path):
    """사람이 대본을 고친 뒤 P5부터 다시 돌릴 수 있어야 한다."""
    _, _, store = run(workspace)
    expected = [
        ("manifest.json",),
        store.articles("A01"),
        store.facts("A01"),
        ("p1", "report", "A01.json"),
        ("p2", "selection", "A01.json"),
        ("p2", "outline", "A01.json"),
        ("p2", "coverage", "A01.json"),
        store.script("A01"),
        store.script_attempt("A01", 1),
        store.script_checks("A01", 1),
        store.j1_attempt("A01", 1),
        store.merged(),
        store.normalized(),
        ("tts", "plan.json"),
        ("meta.json",),
    ]
    for parts in expected:
        assert store.exists(*parts), parts


def test_meta_notes_carry_the_coverage_line(workspace: Path):
    """설계안 §3-5 — 실행 끝 한 줄이 meta 에 남는다."""
    _, _, store = run(workspace)
    assert store.read_json("meta.json")["notes"].startswith("기사 3/3건 (L0 3)")


# ── 오디오 ────────────────────────────────────────────────────────────


def test_audio_is_not_rendered_by_default(workspace: Path):
    """대본까지의 검증에 오디오 라이브러리가 필요해서는 안 된다."""
    _, report, _ = run(workspace, count=1)
    assert report.tts_result is None
    assert report.plan is not None


def test_tts_plan_is_paragraph_based(workspace: Path):
    """오프닝 1 + 문단마다 1 + 클로징 1. 전환 멘트는 첫 문단 클립에 붙는다."""
    script, report, _ = run(workspace)
    paragraphs = sum(len(s.paragraphs) for s in script.segments)
    assert report.plan.calls == 1 + paragraphs + 1
    assert report.plan.clips[1].text.startswith("첫 번째 소식입니다.")
    assert report.plan.clips[-1].pause_ms == 0, "끝나고 숨 쉬지 않는다"


def test_voices_root_is_separate_from_the_manifest_root(workspace: Path):
    """본문은 사용자 데이터이고 참조 음성은 레포 자산이다.

    하나로 묶으면 자료를 어디에 두느냐에 따라 음성이 사라진다 — 실제로 그렇게 됐다.
    `refs/*.wav` 는 gitignore 대상이라 없는 환경에서는 건너뛴다.
    """
    repo = Path(__file__).resolve().parent.parent
    config = Config.load()
    voice = repo / config.tts["voices"]["ANNOUNCER"]
    if not voice.exists():
        pytest.skip(f"참조 음성이 없습니다: {voice} (gitignore)")
    store = ArtifactStore(workspace / "runs", "r_voices")
    _, report = run_episode(
        manifest_of(1),
        config,
        store,
        providers=rehearsal(config),
        root=workspace,
        voices_root=repo,
    )
    assert not any("참조 음성" in w for w in report.plan.warnings), report.plan.warnings
    for path in report.plan.voices.values():
        assert Path(path).exists(), path


def test_audio_skip_reason_reaches_the_report(workspace: Path):
    """두 시간을 기다린 끝에 파일이 없는 것을 알게 되면 안 된다."""
    config = Config.load()
    config.tts = {**config.tts, "voices": {"ANNOUNCER": "없는파일.mp3"}}
    _, report, _ = run(workspace, count=1, config=config, with_audio=True)

    assert report.tts_result is not None
    assert not report.tts_result.rendered
    assert report.tts_result.skipped_reason
    assert report.tts_result.skipped_reason in report.summary()


# ── 생성자와 심판 분리 ───────────────────────────────────────────────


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
