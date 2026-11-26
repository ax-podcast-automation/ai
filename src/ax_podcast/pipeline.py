"""단계 오케스트레이션.

각 단계는 서로를 직접 호출하지 않는다. 여기서만 순서를 안다.
그래야 단계 하나를 따로 다시 돌릴 수 있다.

    P0 → P1 → P2 → P3 → [코드검증] → J1 → (폴백 사다리) → P4 → P5 → TTS
                                                   ↑ 기사마다         ↑ 에피소드

폴백 사다리 (설계안 §3)
-----------------------
기사 N건 입력 → N건 출력. 검증 기준(J1)은 그대로 두고, 실패한 기사는 사실성이 코드로
보장되는 쪽으로 물러난다.

    L0  초안 → 코드 검사 → J1
    L1  지적된 문단만 다시 쓴다 (최대 paragraph_fix 회)
    L2  걸린 문장을 지운다 → 지운 문단만 J1 재판정
    L3  원문 문장을 그대로 이어 붙인다 (stages/fallback.py)
    드롭  L3 도 불가 — 쓸 수 있는 본문 문장이 없을 때만

조립은 전부 코드다 — 오프닝·전환·클로징은 config 의 방송국 멘트, 기사 문단은 한 글자도
바꾸지 않는다 (P4 가 증명한다).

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
    ArticleVerdict,
    EpisodeScript,
    FactSet,
    Manifest,
    RunMeta,
    Segment,
    StageVersions,
    Violation,
)
from .judges import j1_factuality as j1
from .providers import ProviderError, StageProviders
from .run.store import ArtifactStore
from .salience import SalienceScorer
from .stages import fallback
from .stages import p0_ingest as p0
from .stages import p1_facts as p1
from .stages import p2_outline as p2
from .stages import p3_script as p3
from .stages import p4_merge as p4
from .stages import p5_normalize as p5
from .text import budget
from .tts import TTSPlan, build_plan
from .tts.qwen import voices_from_config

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
    #: L0 에서 통과하지 못한 이유. L1~L3 로 간 꼭지만 있다.
    fallback_reason: str | None = None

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
        line = (
            f"{self.article_ref} {self.segment.level} · 카드 {picked}/{cards}장 · "
            f"{self.attempts}차 시도 · {len(self.segment.paragraphs)}문단"
        )
        return f"{line} — {self.fallback_reason}" if self.fallback_reason else line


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
    #: 문장별 재생 시각 (`tts/timeline.json`). 소리를 만들었을 때만 있다.
    timeline: object | None = None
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
        if self.timeline is not None:
            bits.append(self.timeline.summary())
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
    """기사 한 건 → 꼭지 한 건. 드롭은 L3(원문 발췌)까지 실패했을 때만이다.

        P1 → P2 → L0 초안·코드검사·J1 → L1 문단 재작성 → L2 문장 삭제 → L3 원문 발췌

    LLM 경로(P1·P2b·P3·J1)가 어디서 실패하든 — 카드 0장, 호출 실패, 파싱 실패 —
    곧바로 L3 로 간다 (계획 P6). L3 는 P0 문장만 쓴다.
    """
    run = ArticleRun(article_ref=article.article_ref, article=article)
    paragraphs = min(budget.MAX_PARAGRAPHS, paragraphs_ceiling)

    # P1a — 점수를 매기기만 하고 문장을 버리지 않는다. L3 발췌도 이 점수를 쓴다.
    article, run.salience_report = p1.score_salience(article, config.salience, scorer=scorer)
    run.article = article
    store.write_model(article, *store.articles(article.article_ref))

    try:
        # P1b — 여기가 닫힌 세계를 만드는 자리다.
        facts, run.extraction_report = p1.extract(
            article, broadcast_date, providers.for_stage("p1")
        )
        run.facts = facts
        store.write_model(facts, *store.facts(article.article_ref))
        _record_extraction(run.extraction_report, store, article.article_ref)
        if not facts.cards:
            return _excerpt(
                run, config, store, broadcast_date, order, paragraphs, reason="팩트카드가 없습니다"
            )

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
            lead=run.selection_report.lead,
        )
        run.outline = outline
        store.write_json(outline, "p2", "outline", f"{article.article_ref}.json")

        if _ladder(
            run, selected, outline, config, providers, store, order=order, broadcast=broadcast_date
        ):
            _record_coverage(run, facts, store)
            return run
        reason = run.fallback_reason
    except (ProviderError, ValueError) as error:
        # 호출 실패·파싱 실패. 판정이 아니라 배관이 실패한 것이다 — 원문으로 물러난다.
        reason = f"LLM 경로 실패: {type(error).__name__}: {str(error)[:120]}"
    return _excerpt(run, config, store, broadcast_date, order, paragraphs, reason=reason)


#: 폴백 사유에 쓰는 게이트 이름.
_CODE_GATE = "코드 검사"
_J1_GATE = "J1"


@dataclass
class _Gate:
    passed: bool
    segment: Segment
    violations: list
    #: L2 가 지울 자리. span 이 None 이면 문장으로 짚을 수 없는 위반이다.
    spans: list[tuple[str, str | None]]
    label: str = ""


def _ladder(
    run: ArticleRun,
    selected: FactSet,
    outline: dict,
    config: Config,
    providers: StageProviders,
    store: ArtifactStore,
    *,
    order: int,
    broadcast: date | None = None,
) -> bool:
    """L0 → L1 → L2. 통과하면 `run.segment` 를 채우고 True. 못 하면 사유를 남기고 False."""
    ref = selected.article_ref
    p3_provider = providers.for_stage("p3")
    j1_provider = providers.for_stage("j1")

    def gate(segment: Segment, script_report, attempt: int) -> _Gate:
        """코드 검사 → J1. 코드가 결정론적으로 잡는 것에 심판 호출을 쓰지 않는다."""
        run.attempts = attempt
        run.script_reports.append(script_report)
        store.write_model(segment, *store.script_attempt(ref, attempt))
        store.write_json(_findings_json(script_report), *store.script_checks(ref, attempt))
        if not script_report.passed():
            hard = script_report.hard
            return _Gate(
                False,
                segment,
                script_report.violations(),
                [(f.turn_uid, f.span) for f in hard],
                f"{_CODE_GATE} ({', '.join(sorted({f.code for f in hard}))})",
            )
        verdict, j1_report = j1.judge_article(
            selected, segment, j1_provider, gates=config.gates, retry=config.retry, attempt=attempt
        )
        run.j1_reports.append(j1_report)
        store.write_model(verdict, *store.j1_attempt(ref, attempt))
        segment = j1.mark_verified(segment, j1_report)
        if j1_report.passed():
            return _Gate(True, segment, [], [])
        return _j1_failure(segment, verdict, j1_report)

    # L0 — 초안
    segment, script_report = p3.draft(
        selected, outline, p3_provider, order=order, broadcast=broadcast
    )
    result = gate(segment, script_report, 1)
    if result.passed:
        return _accept(run, result.segment, "L0", store)

    # L1 — 지적된 문단만. 같은 자리가 같은 이유로 또 걸리면 다시 써도 안 풀린다.
    limit = max(0, config.retry.paragraph_fix)
    previous = set(result.spans)
    for k in range(1, limit + 1):
        segment, script_report = p3.fix_paragraphs(
            selected,
            outline,
            result.segment,
            result.violations,
            p3_provider,
            attempt=k + 1,
            last=k == limit,
            broadcast=broadcast,
        )
        result = gate(segment, script_report, k + 1)
        if result.passed:
            return _accept(run, result.segment, "L1", store)
        signature = set(result.spans)
        if signature == previous:
            break
        previous = signature

    # L2 — 걸린 문장을 지운다. 지운 문단은 J1 이 다시 본다 (계획 P3).
    cut = fallback.cut(result.segment, result.spans)
    if cut is None:
        run.fallback_reason = f"{result.label} → L2 불가"
        return False
    attempt = run.attempts + 1
    check = p3.verify(cut, selected, attempt=attempt)
    if not check.passed():
        run.fallback_reason = f"{result.label} → L2 뒤에도 코드 검사 실패"
        return False
    store.write_model(cut, *store.fallback(ref, "L2"))
    verdict, j1_report = j1.judge_article(
        selected, cut, j1_provider, gates=config.gates, retry=config.retry, attempt=attempt
    )
    run.j1_reports.append(j1_report)
    store.write_model(verdict, *store.j1_attempt(ref, attempt))
    if not j1_report.passed():
        run.fallback_reason = f"{result.label} → L2 문장 삭제 뒤 J1 재판정 실패"
        return False
    return _accept(run, j1.mark_verified(cut, j1_report), "L2", store)


def _j1_failure(segment: Segment, verdict: ArticleVerdict, j1_report) -> _Gate:
    """J1 FAIL 을 L1 지시와 L2 삭제 자리로 바꾼다.

    판정이 FAIL 인데 span 이 없는 문단(끝까지 ABSTAIN)도 고칠 대상이다. 다만 문장으로
    짚을 수 없으므로 L2 는 그 문단을 지우지 못한다 (span None).
    """
    skip = j1_report.report_tier_turns
    violations = j1.violations_from(verdict, skip=skip)
    located = {v.turn_uid for v in violations}
    unlocated = [
        t.turn_uid
        for t in verdict.turns
        if t.failed() and t.turn_uid not in located and t.turn_uid not in skip
    ]
    texts = {t.turn_uid: t.text for t in segment.turns}
    spans: list[tuple[str, str | None]] = [(v.turn_uid, v.span) for v in violations]
    spans += [(uid, None) for uid in unlocated]
    violations += [
        Violation(
            turn_uid=uid,
            question_id="Q1",
            span=texts.get(uid, "")[:200] or "(빈 문단)",
            instruction="판정을 확정하지 못했습니다. 카드에 분명히 있는 내용만 남기십시오.",
        )
        for uid in unlocated
    ]
    codes = sorted({v.question_id for v in violations})
    return _Gate(False, segment, violations, spans, f"{_J1_GATE} ({', '.join(codes)})")


def _accept(run: ArticleRun, segment: Segment, level: str, store: ArtifactStore) -> bool:
    run.segment = segment.model_copy(update={"level": level})
    store.write_model(run.segment, *store.script(run.article_ref))
    return True


def _excerpt(
    run: ArticleRun,
    config: Config,
    store: ArtifactStore,
    broadcast_date: date,
    order: int,
    paragraphs: int,
    *,
    reason: str | None,
) -> ArticleRun:
    """L3 — 원문 발췌. 쓸 문장이 없을 때만 드롭한다."""
    article = run.article
    assert article is not None
    run.fallback_reason = reason
    label = (run.outline or {}).get("topic_label") or p2.shorten_title(article.title)
    paragraphs = max(config.length.min_paragraphs, paragraphs)
    segment, report = fallback.excerpt(
        article,
        paragraphs=paragraphs,
        chars_budget=budget.chars_for_segment(paragraphs),
        broadcast=broadcast_date,
        order=order,
        topic_label=label,
    )
    store.write_json(report.as_json(), *store.fallback(run.article_ref, "L3"))
    if segment is None:
        run.dropped_reason = f"원문에 쓸 수 있는 본문 문장이 없습니다 ({reason})"
        return run
    run.segment = segment
    store.write_model(segment, *store.script(run.article_ref))
    return run


def _record_extraction(report: object, store: ArtifactStore, ref: str) -> None:
    """P1 리포트. 버린 카드·버린 날짜가 여기 남아야 "왜 이 사실이 대본에 없나"에 답한다."""
    if report is None:
        return
    store.write_json(
        {
            "summary": report.summary(),
            "invalid_cards": report.invalid_cards,
            "dropped_dates": getattr(report, "dropped_dates", []),
            "stale_future": getattr(report, "stale_future", []),
            "skipped_outlook": report.skipped_outlook,
            "fabricated_numbers": [(t, sorted(n)) for t, n in report.fabricated_numbers],
            "fabricated_quotes": report.fabricated_quotes,
            "unknown_speakers": report.unknown_speakers,
            "implausible_dates": [(t, d.isoformat()) for t, d in report.implausible_dates],
        },
        "p1",
        "report",
        f"{ref}.json",
    )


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
    ceiling = budget.max_paragraphs_for_episode(
        len(loaded), template_chars=template_chars(config, manifest)
    )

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


def template_chars(config: Config, manifest: Manifest) -> int:
    """방송국 오프닝·클로징의 실제 글자 수. 길수록 기사 몫이 준다 (설계안 §2-5)."""
    station = config.station
    texts = [*station.opening, *station.closing]
    return sum(len(p4.fill(t, manifest.program_name, manifest.broadcast_date)) for t in texts)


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
    kept = report.kept
    if not kept:
        report.stopped_reason = "통과한 기사가 없습니다" if report.articles else "읽을 자료가 없습니다"
        return _finish(empty, report, manifest, store, providers)

    # P4a — 사용자 순서. 드롭은 L3 까지 실패한 기사뿐이다.
    merged, report.merge_report = p4.merge(
        [a.article for a in kept if a.article],
        [a.segment for a in kept if a.segment],
        episode_id=manifest.episode_id,
        run_id=store.run_id,
        drop=[a.article_ref for a in report.dropped],
    )
    if not report.merge_report.passed():
        report.stopped_reason = report.merge_report.findings[0].detail
        return _finish(merged, report, manifest, store, providers)

    # P4b — 오프닝 · 전환 · 클로징. 전부 config 의 고정 문구다.
    assembled, report.assemble_report = p4.assemble(
        merged, config.station, manifest.program_name, manifest.broadcast_date
    )
    store.write_model(assembled, *store.merged())
    if not report.assemble_report.passed():
        report.stopped_reason = report.assemble_report.fatal[0].detail
        return _finish(assembled, report, manifest, store, providers)

    # P5 — 전부 코드다. 읽기 변환은 text 에만 한다. 검증 기록은 P4 산출물에 남아 있다.
    normalized = p5.normalize(assembled, reading_rules=config.station.reading_rules)
    store.write_model(normalized, *store.normalized())

    report.plan = build_plan(
        normalized,
        voices_from_config(config.tts, root=voices_root or Path.cwd()),
        pause_ms=config.tts.get("pause_ms"),
    )
    store.write_json(
        {
            "calls": report.plan.calls,
            "chars": report.plan.chars,
            "seconds": round(report.plan.seconds, 1),
            "clips": [
                {
                    "id": c.clip_id,
                    "speaker": c.speaker,
                    "kind": c.kind,
                    "article": c.article_ref,
                    "turns": c.turn_uids,
                    "pause_ms": c.pause_ms,
                }
                for c in report.plan.clips
            ],
            "warnings": report.plan.warnings,
        },
        "tts",
        "plan.json",
    )

    if with_audio:
        from .tts.loudness import PEAK_CEILING_DB, TARGET_LUFS
        from .tts.qwen import cloner_from_config, render

        # 결과를 리포트에 담는다. 건너뛴 이유를 버리면 조용한 실패가 된다 —
        # 두 시간을 기다린 끝에 파일이 없는 것을 알게 되는 종류의 사고다.
        report.tts_result = render(
            report.plan,
            store.root,
            cloner=cloner_from_config(config.tts),
            target_lufs=float(config.tts.get("target_lufs", TARGET_LUFS)),
            peak_ceiling_db=float(config.tts.get("peak_ceiling_db", PEAK_CEILING_DB)),
        )
        if report.tts_result.rendered:
            from .tts.timeline import build_timeline

            # 시각은 읽은 글(P5)로 잡고, 화면에는 쓴 글(P5 이전)을 보여준다.
            report.timeline = build_timeline(
                report.plan, report.tts_result.clip_audio, normalized, shown=assembled
            )
            store.write_json(report.timeline.to_json(), "tts", "timeline.json")
    return _finish(normalized, report, manifest, store, providers)


def _finish(
    script: EpisodeScript,
    report: RunReport,
    manifest: Manifest,
    store: ArtifactStore,
    providers: StageProviders,
) -> tuple[EpisodeScript, RunReport]:
    """실행 끝 — meta 와 한 줄 기록 (설계안 §3-5)."""
    report.meta = _meta(manifest, store, report, providers)
    store.write_model(report.meta, "meta.json")
    return script, report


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
