"""단계 오케스트레이션.

각 단계는 서로를 직접 호출하지 않는다. 여기서만 순서를 안다.
그래야 단계 하나를 따로 다시 돌릴 수 있다.

    P0 → P1 → P2 → P3 → [코드검증] → J1 → (폴백 사다리) → P4 → P5 → TTS

낭독 전환 중이다 (docs/pipeline/monologue_impl_plan.md). 이 커밋에서는 J1(L0) 까지 돈다.

모든 단계 출력이 디스크에 남는다
------------------------------
사람이 대본을 고친 뒤 P5부터 다시 돌릴 수 있어야 하고, "이 사람 라벨이 어느 실행,
어느 프롬프트 버전의 출력에 붙었는가"에 답할 수 있어야 한다. 답하지 못하면 측정한
숫자를 나중에 못 쓴다.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

from .config import Config
from .contracts import (
    Article,
    EpisodeScript,
    FactSet,
    Manifest,
    RunMeta,
    Segment,
    StageVersions,
)
from .judges import j1_factuality as j1
from .providers import StageProviders
from .run.store import ArtifactStore
from .salience import SalienceScorer
from .stages import p0_ingest as p0
from .stages import p1_facts as p1
from .stages import p2_outline as p2
from .stages import p3_script as p3
from .text import budget
from .tts import TTSPlan

#: 생성자와 심판이 같은 모델인지 확인할 짝. 같으면 검출률이 무의미해진다.
DISTINCT_PAIRS = (("p3", "j1"),)

#: 요약 줄에 단계를 적는 순서.
LEVELS = ("L0", "L1", "L2", "L3")


@dataclass
class ArticleRun:
    """기사 한 건의 처리 결과. 드롭됐어도 기록은 남는다."""

    article_ref: str
    article: Article | None = None
    facts: FactSet | None = None
    selected: FactSet | None = None
    outline: dict | None = None
    segment: Segment | None = None
    attempts: int = 0
    dropped_reason: str | None = None

    ingest_report: object | None = None
    salience_report: object | None = None
    extraction_report: object | None = None
    selection_report: object | None = None
    outline_report: object | None = None
    script_reports: list[object] = field(default_factory=list)
    j1_reports: list[object] = field(default_factory=list)
    coverage: object | None = None

    @property
    def passed(self) -> bool:
        return self.dropped_reason is None and self.segment is not None

    @property
    def level(self) -> str | None:
        return self.segment.level if self.segment else None

    def summary(self) -> str:
        if self.dropped_reason:
            return f"{self.article_ref} 드롭 — {self.dropped_reason}"
        if not self.segment:
            return f"{self.article_ref} 대본 없음"
        cards = len(self.facts or [])
        picked = len(self.selected or [])
        return (
            f"{self.article_ref} {self.segment.level} · 카드 {picked}/{cards}장 · "
            f"{self.attempts}차 시도 · {len(self.segment.paragraphs)}문단"
        )


@dataclass
class RunReport:
    """실행 하나의 전부. 발표에 쓸 숫자가 여기서 나온다."""

    run_id: str
    episode_id: str
    articles: list[ArticleRun] = field(default_factory=list)
    merge_report: object | None = None
    assemble_report: object | None = None
    plan: TTSPlan | None = None
    #: 소리를 만들었는가. `--audio` 없이 돌면 None 이다.
    tts_result: object | None = None
    meta: RunMeta | None = None
    stopped_reason: str | None = None

    @property
    def kept(self) -> list[ArticleRun]:
        return [a for a in self.articles if a.passed]

    @property
    def dropped(self) -> list[ArticleRun]:
        return [a for a in self.articles if not a.passed]

    def coverage_line(self) -> str:
        """`기사 5/5건 (L0 2 · L1 1 · L2 1 · L3 1)` — 설계안 §3-5 의 한 줄."""
        counts = Counter(a.level for a in self.kept)
        levels = " · ".join(f"{lv} {counts[lv]}" for lv in LEVELS if counts[lv])
        line = f"기사 {len(self.kept)}/{len(self.articles)}건"
        return f"{line} ({levels})" if levels else line

    def passed(self) -> bool:
        return self.stopped_reason is None and bool(self.kept)

    def summary(self) -> str:
        if self.stopped_reason:
            return f"중단 — {self.stopped_reason}"
        bits = [self.coverage_line()]
        if self.plan is not None:
            bits.append(f"TTS {self.plan.summary()}")
        if self.tts_result is not None:
            bits.append(self.tts_result.summary())
        return " · ".join(bits)


# ── P0 — 입력 읽기 ────────────────────────────────────────────────────


def load_articles(manifest: Manifest, *, root: Path | str = ".") -> list[tuple[Article, object]]:
    """붙여넣은 본문을 읽어 기사로 만든다.

    본문은 `Source.storage_key` 가 가리키는 파일에 있다. 붙여넣기 하나가 기사 하나이고,
    첫 줄이 제목이다 — `p0.parse()` 가 CMS 헤더에서 발행일도 찾아낸다.
    """
    out: list[tuple[Article, object]] = []
    for index, source in enumerate(sorted(manifest.sources, key=lambda s: s.order), start=1):
        if not source.storage_key:
            continue
        path = Path(root) / source.storage_key
        parsed = p0.parse(path.read_text(encoding="utf-8"))
        article, report = p0.ingest(
            parsed,
            article_ref=f"A{index:02d}",
            source_id=source.source_id,
            order=source.order,
            broadcast_date=manifest.broadcast_date,
        )
        out.append((article, report))
    return out


# ── 기사 하나 ─────────────────────────────────────────────────────────


def run_article(
    article: Article,
    broadcast_date: date,
    config: Config,
    providers: StageProviders,
    store: ArtifactStore,
    *,
    order: int,
    paragraphs_ceiling: int,
    scorer: SalienceScorer | None = None,
) -> ArticleRun:
    """P1 → P2 → P3 → 코드 검사 → J1. 꼭지 하나가 완성되거나 드롭된다."""
    run = ArticleRun(article_ref=article.article_ref, article=article)

    # P1a — 점수를 매기기만 하고 문장을 버리지 않는다.
    article, run.salience_report = p1.score_salience(article, config.salience, scorer=scorer)
    run.article = article
    store.write_model(article, *store.articles(article.article_ref))

    # P1b — 여기가 닫힌 세계를 만드는 자리다. Judge가 없으므로 리포트가 유일한 관측점이다.
    facts, run.extraction_report = p1.extract(article, broadcast_date, providers.for_stage("p1"))
    run.facts = facts
    store.write_model(facts, *store.facts(article.article_ref))
    if not facts.cards:
        run.dropped_reason = "팩트카드가 없습니다"
        return run

    # P2a — 압축이 기본 상황이다. 실기사 전부가 꼭지 예산보다 길다.
    wanted = budget.paragraphs_for_facts(len(facts))
    paragraphs = max(config.length.min_paragraphs, min(wanted, paragraphs_ceiling))
    selected, run.selection_report = p2.select(facts, article, paragraphs, config.selection)
    run.selected = selected
    store.write_json(
        {"selected": [c.fact_id for c in selected.cards], "paragraphs": paragraphs},
        "p2",
        "selection",
        f"{article.article_ref}.json",
    )

    # P2b
    outline, run.outline_report = p2.outline(
        selected,
        paragraphs,
        providers.for_stage("p2b"),
        title=article.title,
        subheadings=getattr(run.ingest_report, "subheadings", None) or [],
    )
    run.outline = outline
    store.write_json(outline, "p2", "outline", f"{article.article_ref}.json")

    # P3 → 코드 검사 → J1 (L0). 실패 처리는 4단계에서 폴백 사다리로 바뀐다.
    ref = article.article_ref
    run.attempts = 1
    segment, script_report = p3.draft(selected, outline, providers.for_stage("p3"), order=order)
    run.script_reports.append(script_report)
    store.write_model(segment, *store.script_attempt(ref, 1))
    store.write_json(_findings_json(script_report), *store.script_checks(ref, 1))
    if not script_report.passed():
        codes = ", ".join(sorted({f.code for f in script_report.hard}))
        run.dropped_reason = f"코드 검사 ({codes})"
        return run

    verdict, j1_report = j1.judge_article(
        selected, segment, providers.for_stage("j1"), gates=config.gates, retry=config.retry
    )
    run.j1_reports.append(j1_report)
    store.write_model(verdict, *store.j1_attempt(ref, 1))
    if not j1_report.passed():
        codes = ", ".join(sorted({v.question_id for v in j1.violations_from(verdict)}))
        run.dropped_reason = f"J1 ({codes})"
        return run

    run.segment = j1.mark_verified(segment, j1_report).model_copy(update={"level": "L0"})
    store.write_model(run.segment, *store.script(ref))
    _record_coverage(run, facts, store)
    return run


def _record_coverage(run: ArticleRun, facts: FactSet, store: ArtifactStore) -> None:
    """P2c — 카드→대본 방향. J1은 이 누락을 볼 수 없다."""
    if run.selected is None or run.segment is None:
        return
    run.coverage = p2.coverage(run.selected, run.segment, all_cards=facts)
    store.write_json(
        {
            "recall": run.coverage.recall,
            "missing": run.coverage.missing,
            "phantom": run.coverage.phantom,
            "dropped_by_selection": run.coverage.dropped_by_selection,
        },
        "p2",
        "coverage",
        f"{run.article_ref}.json",
    )


def _findings_json(report: object) -> dict:
    """검사 결과를 아티팩트로 남긴다. 폴백으로 간 꼭지는 왜 갔는지 이 파일이 말해준다."""

    def rows(findings):
        return [
            {"code": f.code, "turn_uid": f.turn_uid, "detail": f.detail, "span": f.span}
            for f in findings
        ]

    return {
        "article_ref": report.article_ref,
        "attempt": report.attempt,
        "passed": report.passed(),
        "hard": rows(report.hard),
        "soft": rows(report.soft),
    }


# ── 에피소드 ──────────────────────────────────────────────────────────


def produce_segments(
    manifest: Manifest,
    config: Config,
    store: ArtifactStore,
    *,
    providers: StageProviders,
    articles: list[Article] | None = None,
    root: Path | str = ".",
) -> list[ArticleRun]:
    """P0 부터 꼭지까지, 기사마다. 입력 N건 → 기록 N건."""
    loaded = [(a, None) for a in articles] if articles else load_articles(manifest, root=root)
    scorer = _scorer(config)
    ceiling = budget.max_paragraphs_for_episode(len(loaded))

    runs: list[ArticleRun] = []
    for index, (article, ingest_report) in enumerate(loaded, start=1):
        article_run = run_article(
            article,
            manifest.broadcast_date,
            config,
            providers,
            store,
            order=index,
            paragraphs_ceiling=ceiling,
            scorer=scorer,
        )
        article_run.ingest_report = ingest_report
        runs.append(article_run)
    return runs


def run_episode(
    manifest: Manifest,
    config: Config,
    store: ArtifactStore,
    *,
    providers: StageProviders | None = None,
    articles: list[Article] | None = None,
    root: Path | str = ".",
    voices_root: Path | str | None = None,
    with_audio: bool = False,
) -> tuple[EpisodeScript, RunReport]:
    """에피소드 하나를 만든다.

    Args:
        articles: 이미 구조화된 기사. 서비스가 사용자 입력 발행일을 들고 있을 때 쓴다.
            없으면 manifest의 `storage_key` 에서 읽는다.
        root: manifest 의 `storage_key` 를 푸는 기준. 붙여넣은 본문이 있는 곳이다.
        voices_root: config 의 참조 음성 경로를 푸는 기준. 기본은 현재 디렉터리다.
        with_audio: True면 소리까지 만든다.
    """
    _ = (voices_root, with_audio)
    providers = providers or StageProviders(config.models)
    report = RunReport(run_id=store.run_id, episode_id=manifest.episode_id)
    empty = EpisodeScript(episode_id=manifest.episode_id, run_id=store.run_id)
    store.write_model(manifest, "manifest.json")

    # 생성자와 심판이 같으면 검출률이 "판정이 정확하다"가 아니라 "자기편을 들었다"다.
    for generator, judge in DISTINCT_PAIRS:
        providers.assert_distinct(generator, judge)

    if not manifest.sources and not articles:
        report.stopped_reason = "읽을 자료가 없습니다"
        return empty, report

    report.articles = produce_segments(
        manifest, config, store, providers=providers, articles=articles, root=root
    )
    if not report.articles:
        report.stopped_reason = "읽을 자료가 없습니다"
        return empty, report

    report.stopped_reason = "P4 이후는 아직 연결되지 않았습니다 (낭독 전환 3단계)"
    report.meta = _meta(manifest, store, report, providers)
    store.write_model(report.meta, "meta.json")
    return empty, report


def _scorer(config: Config) -> SalienceScorer | None:
    """채점기를 기사마다 새로 만들면 기사 수만큼 477MB를 읽는다."""
    checkpoint = config.salience.checkpoint
    if not checkpoint or not checkpoint.exists():
        return None
    return SalienceScorer(
        checkpoint,
        encoder=config.salience.encoder,
        max_token_length=config.salience.max_token_length,
        max_sentences=config.salience.max_sentences,
        device=config.salience.device,
    )


def _meta(
    manifest: Manifest, store: ArtifactStore, report: RunReport, providers: StageProviders
) -> RunMeta:
    """어떤 모델·어떤 프롬프트로 돌렸는가.

    없으면 "이 사람 라벨이 어느 실행의 출력에 붙었는가"에 답할 수 없고,
    답하지 못하면 측정한 숫자를 나중에 못 쓴다.
    """
    hashes: dict[str, str] = {}
    for article in report.articles:
        for stage, source in (("p1", article.extraction_report), ("p2b", article.outline_report)):
            if digest := getattr(source, "prompt_digest", None):
                hashes[stage] = digest
        for script_report in article.script_reports:
            if digest := getattr(script_report, "prompt_digest", None):
                hashes["p3"] = digest
        for j1_report in article.j1_reports:
            if digest := getattr(j1_report, "prompt_digest", None):
                hashes["j1"] = digest

    def model_of(stage: str) -> str | None:
        try:
            provider = providers.for_stage(stage)
        except KeyError:
            return None
        return f"{provider.name}:{provider.model}"

    return RunMeta(
        run_id=store.run_id,
        episode_id=manifest.episode_id,
        stage_versions=StageVersions(
            p1_model=model_of("p1"),
            p2_model=model_of("p2b"),
            p3_model=model_of("p3"),
            j1_model=model_of("j1"),
            prompt_hashes=hashes,
        ),
        notes=report.summary(),
    )
