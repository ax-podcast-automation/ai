"""파이프라인 배선.

단계를 따로 테스트하면 각자 통과하면서 배관이 끊겨 있을 수 있다. 여기서는 실기사
3건으로 **끝까지** 돌려서 에피소드가 나오는지, 아티팩트가 떨어지는지를 본다.

루프가 둘이고 성격이 다르다.

    J1 FAIL  꼭지 **전체**를 다시 쓴다. 한도를 넘기면 그 기사를 드롭한다
    J2 FAIL  브릿지 **하나**만 다시 만든다. 한도를 넘기면 최소 형태로 폴백한다

드롭은 멈춤이 아니다. 남은 기사로 에피소드를 만들고, 무엇을 왜 뺐는지 남긴다.
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pytest

from ax_podcast.config import Config, RetryConfig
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


# ── 끝까지 ────────────────────────────────────────────────────────────


def test_three_real_articles_become_an_episode(workspace: Path):
    script, report, _ = run(workspace)

    assert report.passed(), report.summary()
    assert len(report.kept) == 3
    assert len(script.segments) == 3
    # 오프닝 2턴 + 클로징 3턴이 코드로 들어간다.
    assert len(script.opening) == 2 and len(script.closing) == 3


def test_episode_reads_as_broadcast(workspace: Path):
    script, _, _ = run(workspace)
    turns = script.all_turns()

    assert turns[0].text.startswith("가장 빠르고 정확한 오늘의 소식")
    assert "이천이십육년 구월 이십구일 화요일" in turns[0].text, "날짜를 코드가 읽기까지 만든다"
    # P5a 가 `네,` 를 `네.` 로 끊는다 — 쉼표를 두면 TTS가 음을 올리며 끌어 어색해진다.
    assert script.segments[0].turns[0].text.startswith("네. 그럼 첫 번째 소식입니다.")
    assert "이제 오늘 준비한 마지막 소식이네요" in script.segments[-1].turns[0].text
    assert turns[-1].text.endswith("지금까지 둥실둥실이었습니다.")


def test_speakers_alternate_end_to_end(workspace: Path):
    script, _, _ = run(workspace)
    speakers = [t.speaker for t in script.all_turns()]
    assert all(a != b for a, b in zip(speakers, speakers[1:]))


def test_everything_is_verified_or_template(workspace: Path):
    """아무도 보지 않은 문장이 방송에 나가면 안 된다."""
    script, _, _ = run(workspace)
    assert script.unverified() == []
    for turn in script.all_turns():
        assert turn.verified_by in {"J1", "J2", "code"}, (turn.turn_uid, turn.verified_by)


def test_numbers_are_normalized_for_tts(workspace: Path):
    """P5a 를 거친 대본이 나와야 소리로 들어볼 수 있다."""
    script, _, _ = run(workspace)
    body = " ".join(t.text for t in script.all_turns())
    assert "20.7%" not in body
    assert "이십 점 칠 퍼센트" in body
    assert "%" not in body and "(" not in body


def test_tts_plan_is_group_based(workspace: Path):
    """문장마다 쪼개면 억양이 끊긴다. 묶음 단위로 넘긴다."""
    script, report, _ = run(workspace)
    assert report.plan is not None
    assert report.plan.calls == len(script.all_turns())
    assert report.plan.warnings == [], report.plan.warnings
    assert report.plan.clips[-1].pause_ms == 0, "끝나고 숨 쉬지 않는다"


def test_episode_length_lands_near_the_target(workspace: Path):
    """길이는 목표가 아니라 결과값이다. 창에 가까운지만 본다."""
    _, report, _ = run(workspace)
    assert 240 <= report.plan.seconds <= 900


# ── 아티팩트 ──────────────────────────────────────────────────────────


def test_every_stage_leaves_an_artifact(workspace: Path):
    """사람이 대본을 고친 뒤 P5부터 다시 돌릴 수 있어야 한다."""
    _, _, store = run(workspace)
    expected = [
        ("manifest.json",),
        store.articles("A01"),
        store.facts("A01"),
        ("p2", "selection", "A01.json"),
        ("p2", "outline", "A01.json"),
        ("p2", "coverage", "A01.json"),
        store.script("A01"),
        store.script_attempt("A01", 1),
        store.j1_attempt("A01", 1),
        store.bridge("X.BR.A01-A02"),
        store.merged(),
        ("j2", "report.json"),
        store.normalized(),
        ("tts", "plan.json"),
        ("meta.json",),
    ]
    for parts in expected:
        assert store.exists(*parts), parts


def test_meta_records_models_and_prompt_versions(workspace: Path):
    """"이 라벨이 어느 실행·어느 프롬프트의 출력인가"에 답하지 못하면 숫자를 못 쓴다."""
    _, report, store = run(workspace)
    meta = report.meta
    assert meta.run_id == store.run_id
    versions = meta.stage_versions
    assert versions.p3_model and versions.j1_model
    assert {"p1", "p2b", "p3", "j1", "j2"} <= set(versions.prompt_hashes)
    assert all(len(h) == 12 for h in versions.prompt_hashes.values())


def test_j1_attempts_are_kept_per_attempt(workspace: Path):
    """j1/{ref}/attempt_{n}.json 을 모으면 그게 캘리브레이션 라벨링 대상이다."""
    _, _, store = run(workspace)
    assert store.exists(*store.j1_attempt("A01", 1))


def test_trend_row_is_logged(workspace: Path):
    """자연스러움을 재작성 횟수와 함께 쌓아야 추세가 된다."""
    _, report, store = run(workspace)
    row = json.loads(store.path("j2", "report.json").read_text(encoding="utf-8"))
    assert row["naturalness"] == 3
    assert "j1_rewrites" in row and "bridge_retries" in row


# ── 드롭 — 멈추지 않는다 ─────────────────────────────────────────────


def test_article_failing_j1_is_dropped_not_fatal(workspace: Path, monkeypatch):
    """남은 기사로 에피소드를 만든다. 무엇을 왜 뺐는지 남긴다."""
    from ax_podcast.judges import j1_factuality

    original = j1_factuality.judge_article

    def fail_a02(facts, segment, provider, **kw):
        verdict, report = original(facts, segment, provider, **kw)
        if segment.article_ref == "A02":
            report.verdict.turns[0].answers[0] = report.verdict.turns[0].answers[0].model_copy(
                update={"verdict": "VIOLATION", "span": segment.turns[0].text[:10]}
            )
        return report.verdict, report

    monkeypatch.setattr(j1_factuality, "judge_article", fail_a02)
    _, report, _ = run(workspace)

    assert report.passed(), "남은 기사로 계속 간다"
    assert [a.article_ref for a in report.dropped] == ["A02"]
    assert "사람 검토 큐" in report.dropped[0].dropped_reason
    assert [a.article_ref for a in report.kept] == ["A01", "A03"]


def test_repeated_j1_violation_stops_before_the_limit(workspace: Path, monkeypatch):
    """같은 자리가 같은 이유로 또 걸리면 다시 써도 안 풀린다. 남은 재시도는 돈만 쓴다."""
    from ax_podcast.judges import j1_factuality

    original = j1_factuality.judge_article

    def always_fail(facts, segment, provider, **kw):
        verdict, report = original(facts, segment, provider, **kw)
        report.verdict.turns[0].answers[0] = report.verdict.turns[0].answers[0].model_copy(
            update={"verdict": "VIOLATION", "span": segment.turns[0].text[:10]}
        )
        return report.verdict, report

    monkeypatch.setattr(j1_factuality, "judge_article", always_fail)
    config = Config.load()
    config.retry = RetryConfig(j1_rewrite=3, j2_bridge=3, abstain_resample=1)
    _, report, store = run(workspace, count=1, config=config)

    assert not report.passed()
    assert store.exists(*store.j1_attempt("A01", 1))
    assert store.exists(*store.j1_attempt("A01", 2)), "한 번은 다시 써봐야 반복인지 안다"
    assert not store.exists(*store.j1_attempt("A01", 3)), "3회째는 돈만 쓴다"

    reason = report.dropped[0].dropped_reason
    assert "같은 위반 반복" in reason, reason
    assert "J1" in reason, reason


def _always_fails_the_code_gate(monkeypatch):
    """코드 검사가 매번 같은 하드 위반을 잡는 상태를 만든다 — 실측 A03이 그랬다."""
    from ax_podcast.stages import p3_script
    from ax_podcast.text import checks

    original = p3_script.verify

    def with_an_empty_question(segment, facts, outline, **kw):
        report = original(segment, facts, outline, **kw)
        report.findings.append(
            checks.Finding("EMPTY_TEXT", f"{segment.article_ref}.T007", "FOLLOWUP_Q 본문이 비었습니다")
        )
        return report

    monkeypatch.setattr(p3_script, "verify", with_an_empty_question)


def test_code_gate_drop_does_not_blame_j1(workspace: Path, monkeypatch):
    """코드 검사에서 막힌 것을 "J1 재작성 초과"로 적으면, 호출된 적 없는 심판을 의심한다.

    실측에서 그랬다 — A03은 J1 판정 기록이 하나도 없는데 사유는 J1을 가리켰다.
    """
    _always_fails_the_code_gate(monkeypatch)
    _, report, store = run(workspace, count=1)

    reason = report.dropped[0].dropped_reason
    assert "코드 검사" in reason, reason
    assert "J1" not in reason, reason
    assert "EMPTY_TEXT" in reason, "무엇이 막았는지 사유에 있어야 한다"
    assert not store.exists(*store.j1_attempt("A01", 1)), "코드가 잡으면 J1을 부르지 않는다"


def test_check_findings_are_written_for_every_attempt(workspace: Path, monkeypatch):
    """드롭된 기사는 대본이 안 써진다. 이 파일이 사유를 말하는 유일한 기록이다."""
    _always_fails_the_code_gate(monkeypatch)
    _, _, store = run(workspace, count=1)

    for attempt in (1, 2):
        path = store.path(*store.script_checks("A01", attempt))
        assert path.exists(), f"{attempt}차 검사 결과가 없다"
        saved = json.loads(path.read_text(encoding="utf-8"))
        assert saved["passed"] is False
        assert [f["code"] for f in saved["hard"]] == ["EMPTY_TEXT"]
        assert saved["hard"][0]["turn_uid"] == "A01.T007"


def test_repeated_code_violation_stops_before_the_limit(workspace: Path, monkeypatch):
    """실측 A03은 3회가 전부 같은 EMPTY_TEXT 였다. pro 호출 하나가 통째로 낭비였다."""
    _always_fails_the_code_gate(monkeypatch)
    _, report, store = run(workspace, count=1)

    assert report.dropped[0].attempts == 2
    assert not store.exists(*store.script_checks("A01", 3))

    reason = report.dropped[0].dropped_reason
    assert "같은 위반 반복" in reason, reason
    assert "EMPTY_TEXT" in reason, reason


def test_passing_article_also_records_its_checks(workspace: Path):
    """통과한 기사의 리포트 항목도 남아야 추세를 볼 수 있다."""
    _, _, store = run(workspace, count=1)
    saved = json.loads(store.path(*store.script_checks("A01", 1)).read_text(encoding="utf-8"))
    assert saved["passed"] is True
    assert saved["hard"] == []


def _blanks_a_followup_question(monkeypatch):
    """물을 거리가 없어 질문이 비는 상태. 다시 써도 같은 자리가 또 빈다."""
    from ax_podcast.stages import p3_script

    original_draft, original_rewrite = p3_script.draft, p3_script.rewrite

    def blank(segment):
        done = False
        turns = []
        for turn in segment.turns:
            if not done and turn.role == "FOLLOWUP_Q":
                turns.append(turn.model_copy(update={"text": "", "parts": None}))
                done = True
            else:
                turns.append(turn)
        return segment.model_copy(update={"turns": turns})

    def draft(facts, outline, provider, **kw):
        segment, _ = original_draft(facts, outline, provider, **kw)
        segment = blank(segment)
        return segment, p3_script.verify(segment, facts, outline)

    def rewrite(facts, outline, segment, violations, provider, *, attempt, max_attempts):
        new, _ = original_rewrite(
            facts, outline, segment, violations, provider,
            attempt=attempt, max_attempts=max_attempts,
        )
        new = blank(new)
        return new, p3_script.verify(new, facts, outline, attempt=attempt)

    monkeypatch.setattr(p3_script, "draft", draft)
    monkeypatch.setattr(p3_script, "rewrite", rewrite)


def test_unanswerable_pair_is_trimmed_instead_of_dropping_the_article(
    workspace: Path, monkeypatch
):
    """기사 하나가 막혔다고 통째로 버리면 "돌렸는데 결과가 덜 나왔다"가 된다.

    쌍 하나를 빼서 나머지가 멀쩡하면 그게 낫다. 실측 A03이 이 경우였다.
    """
    _blanks_a_followup_question(monkeypatch)
    _, report, _ = run(workspace, count=1)

    assert report.passed(), "꼭지가 살아야 한다"
    kept = report.kept[0]
    assert kept.salvaged, "덜어낸 턴이 기록돼야 한다"
    assert "덜어냄" in kept.summary()
    assert all(t.role != "FOLLOWUP_Q" or t.text for t in kept.segment.turns)


def test_trimming_below_the_minimum_drops_the_article(workspace: Path, monkeypatch):
    """쌍이 최소치도 안 남으면 꼭지라고 할 수 없다. 그때는 드롭이 맞다."""
    _blanks_a_followup_question(monkeypatch)
    config = Config.load()
    config.length.min_pairs = 4  # 한 쌍 빼면 3쌍이 되어 최소치를 못 채운다
    _, report, _ = run(workspace, count=1, config=config)

    assert not report.passed()
    assert "같은 위반 반복" in report.dropped[0].dropped_reason


def test_all_articles_dropped_stops_the_episode(workspace: Path, monkeypatch):
    from ax_podcast.stages import p1_facts

    monkeypatch.setattr(
        p1_facts,
        "extract",
        lambda article, broadcast, provider, **kw: (
            p1_facts.FactSet(article_ref=article.article_ref),
            p1_facts.ExtractionReport(article_ref=article.article_ref),
        ),
    )
    _, report, _ = run(workspace)
    assert not report.passed()
    assert "통과한 기사가 없습니다" in report.stopped_reason


# ── 브릿지 루프 ───────────────────────────────────────────────────────


def test_failing_bridge_falls_back_without_stopping(workspace: Path, monkeypatch):
    """브릿지가 투박한 것이 에피소드가 없는 것보다 낫다."""
    from ax_podcast.judges import j2_integration

    def always_fail(prev, label, text, provider, **kw):
        return j2_integration.BridgeVerdict(
            turn_uid=kw.get("turn_uid", ""), verdict="FAIL", span=text[:10], explanation="x"
        )

    monkeypatch.setattr(j2_integration, "gate_bridge", always_fail)
    script, report, _ = run(workspace)

    assert report.passed()
    assert report.bridge_retries > 0
    bridges = [s.turns[0].parts.bridge.text for s in script.segments[1:]]
    assert all("다음 소식입니다" in b for b in bridges)


def test_bridge_count_is_segments_minus_one(workspace: Path):
    _, report, store = run(workspace)
    assert report.assemble_report.bridges == 2
    assert store.exists(*store.bridge("X.BR.A01-A02"))
    assert store.exists(*store.bridge("X.BR.A02-A03"))


# ── 소리 — 건너뛰어도 조용히 넘어가지 않는다 ─────────────────────────


def test_audio_skip_reason_reaches_the_report(workspace: Path):
    """두 시간을 기다린 끝에 파일이 없는 것을 알게 되면 안 된다.

    참조 음성이 없으면 건너뛰는 것이 맞다. 다만 **이유가 리포트에 올라와야** 한다.
    """
    config = Config.load()
    config.tts = {**config.tts, "voices": {"ANCHOR": "없는파일.mp3"}}
    _, report, _ = run(workspace, count=1, config=config, with_audio=True)

    assert report.tts_result is not None
    assert not report.tts_result.rendered
    assert report.tts_result.skipped_reason
    assert report.tts_result.skipped_reason in report.summary()


def test_voices_root_is_separate_from_the_manifest_root(workspace: Path):
    """본문은 사용자 데이터이고 참조 음성은 레포 자산이다.

    하나로 묶으면 자료를 어디에 두느냐에 따라 음성이 사라진다 — 실제로 그렇게 됐다.
    """
    repo = Path(__file__).resolve().parent.parent
    config = Config.load()
    store = ArtifactStore(workspace / "runs", "r_voices")
    _, report = run_episode(
        manifest_of(1),
        config,
        store,
        providers=rehearsal(config),
        root=workspace,
        voices_root=repo,
    )
    assert report.plan.warnings == [], report.plan.warnings
    for path in report.plan.voices.values():
        assert Path(path).exists(), path


def test_audio_is_not_rendered_by_default(workspace: Path):
    """대본까지의 검증에 오디오 라이브러리가 필요해서는 안 된다."""
    _, report, _ = run(workspace, count=1)
    assert report.tts_result is None
    assert report.plan is not None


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


# ── 한 꼭지 에피소드 ─────────────────────────────────────────────────


def test_single_article_episode_works(workspace: Path):
    """자료 수가 적어도 멈추지 않는다. 브릿지가 없고 `마지막 소식` 문구를 못 넣는다."""
    script, report, _ = run(workspace, count=1)
    assert report.passed()
    assert len(script.segments) == 1
    assert report.assemble_report.bridges == 0
    assert "LEAD_LAST_SKIPPED" in {f.code for f in report.assemble_report.soft}
