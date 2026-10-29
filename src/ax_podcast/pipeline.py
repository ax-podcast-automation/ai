"""단계 오케스트레이션.

각 단계는 서로를 직접 호출하지 않는다. 여기서만 순서를 안다.
그래야 단계 하나를 따로 다시 돌릴 수 있다.

    P0 → P1 → P2 → P3 → [코드검증] → J1 → P4a → P4b → P4c → J2 → P5 → TTS
                            ↑____재작성 최대 3회____|              게이트

루프가 둘이고 성격이 다르다
--------------------------
    J1 FAIL  꼭지 **전체**를 다시 쓴다. 턴만 고치면 질문과 답변의 짝이 깨진다.
             한도를 넘기면 그 기사를 드롭한다 — 남은 기사로 에피소드를 만든다
    J2 FAIL  브릿지 **하나**만 다시 만든다. 슬롯이 독립이라 나머지가 깨지지 않는다.
             한도를 넘기면 최소 형태로 폴백한다 — 파이프라인을 멈추지 않는다

기사 드롭은 P4b 실행 **전에** 확정된다. 드롭 전에 브릿지를 만들면 존재하지 않는
기사를 가리킨다.

모든 단계 출력이 디스크에 남는다
------------------------------
사람이 대본을 고친 뒤 P5부터 다시 돌릴 수 있어야 하고, "이 사람 라벨이 어느 실행,
어느 프롬프트 버전의 출력에 붙었는가"에 답할 수 있어야 한다. 답하지 못하면 측정한
숫자를 나중에 못 쓴다.
"""

from __future__ import annotations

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
)
from .judges import j1_factuality as j1
from .judges import j2_integration as j2
from .providers import StageProviders
from .run.store import ArtifactStore
from .salience import SalienceScorer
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
DISTINCT_PAIRS = (("p3", "j1"), ("p4b", "j2"))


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
    #: 살리려고 덜어낸 턴. 비어 있으면 손대지 않은 것이다.
    salvaged: list[str] = field(default_factory=list)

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

    def summary(self) -> str:
        if self.dropped_reason:
            return f"{self.article_ref} 드롭 — {self.dropped_reason}"
        cards = len(self.facts or [])
        picked = len(self.selected or [])
        trimmed = f" · {len(self.salvaged)}턴 덜어냄" if self.salvaged else ""
        return (
            f"{self.article_ref} 카드 {picked}/{cards}장 · "
            f"{self.attempts}차 시도 · {len(self.segment.turns) if self.segment else 0}턴{trimmed}"
        )


@dataclass
class RunReport:
    """실행 하나의 전부. 발표에 쓸 숫자가 여기서 나온다."""

    run_id: str
    episode_id: str
    articles: list[ArticleRun] = field(default_factory=list)
    merge_report: object | None = None
    assemble_report: object | None = None
    j2_report: object | None = None
    bridge_retries: int = 0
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

    @property
    def j1_rewrites(self) -> int:
        """재작성 총 횟수. 자연스러움 점수와 함께 쌓아 추세를 본다."""
        return sum(max(0, a.attempts - 1) for a in self.articles)

    def passed(self) -> bool:
        return self.stopped_reason is None and bool(self.kept)

    def summary(self) -> str:
        if self.stopped_reason:
            return f"중단 — {self.stopped_reason}"
        bits = [f"기사 {len(self.kept)}/{len(self.articles)}건"]
        if self.j1_rewrites:
            bits.append(f"재작성 {self.j1_rewrites}회")
        if self.bridge_retries:
            bits.append(f"브릿지 재생성 {self.bridge_retries}회")
        if self.j2_report is not None:
            bits.append(self.j2_report.summary())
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
    is_lead: bool,
    pairs_ceiling: int,
    scorer: SalienceScorer | None = None,
) -> ArticleRun:
    """P1 → P2 → P3 → J1. 꼭지 하나가 완성되거나 드롭된다."""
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
    wanted = budget.pairs_for_facts(len(facts))
    pairs = max(config.length.min_pairs, min(wanted, pairs_ceiling))
    selected, run.selection_report = p2.select(facts, article, pairs, config.selection)
    run.selected = selected
    store.write_json(
        {"selected": [c.fact_id for c in selected.cards], "pairs": pairs},
        "p2",
        "selection",
        f"{article.article_ref}.json",
    )

    # P2b — 인트로 fact_id 선언이 핵심 산출물이다. 없으면 intro_strict 를 켤 수 없다.
    outline, run.outline_report = p2.outline(
        selected,
        pairs,
        providers.for_stage("p2b"),
        title=article.title,
        subheadings=getattr(run.ingest_report, "subheadings", None) or [],
    )
    run.outline = outline
    store.write_json(outline, "p2", "outline", f"{article.article_ref}.json")

    # P3 ↔ J1 루프. 꼭지 전체를 다시 쓴다 — 턴만 고치면 질문과 답변의 짝이 깨진다.
    segment, run = _script_loop(
        selected, outline, config, providers, store, run, order=order, is_lead=is_lead
    )
    if segment is None:
        return run

    run.segment = segment
    store.write_model(segment, *store.script(article.article_ref))

    # P2c — 카드→대본 방향. J1은 이 누락을 볼 수 없다.
    run.coverage = p2.coverage(selected, segment, all_cards=facts)
    store.write_json(
        {
            "recall": run.coverage.recall,
            "missing": run.coverage.missing,
            "phantom": run.coverage.phantom,
            "dropped_by_selection": run.coverage.dropped_by_selection,
        },
        "p2",
        "coverage",
        f"{article.article_ref}.json",
    )
    return run


#: 드롭 사유에 쓰는 게이트 이름. 둘은 비용도 성격도 다르다 — 코드 검사는 공짜이고
#: 정답이 결정론적이며, J1은 호출마다 돈이 들고 판정이 들어간다.
_CODE_GATE = "코드 검사"
_J1_GATE = "J1 재작성"


def _findings_json(report: object) -> dict:
    """검사 결과를 아티팩트로 남긴다.

    드롭된 기사는 대본이 안 써지므로, 이 파일이 **왜 떨어졌는지 말해주는 유일한 기록**이다.
    없으면 저장된 대본에 검사를 다시 돌려야 사유를 알 수 있다 — 실제로 그랬다.
    """

    def rows(findings):
        return [{"code": f.code, "turn_uid": f.turn_uid, "detail": f.detail} for f in findings]

    return {
        "article_ref": report.article_ref,
        "attempt": report.attempt,
        "passed": report.passed(),
        "hard": rows(report.hard),
        "soft": rows(report.soft),
    }


def _salvage(
    segment: Segment,
    facts: FactSet,
    outline: dict,
    config: Config,
    *,
    attempt: int,
) -> tuple[Segment, object, list[str]] | None:
    """막힌 쌍만 덜어내고 꼭지를 살린다. 못 살리면 None.

    기사 하나가 막혔다고 통째로 버리면 에피소드가 짧아지고, 방송국 입장에서는
    "돌렸는데 결과가 덜 나왔다"가 된다. 쌍 하나를 빼서 나머지가 멀쩡하면 그게 낫다.

    조용히 넘어가지 않는다 — 뺀 턴은 리포트에 남고, 빠진 카드는 P2c 커버리지에
    missing 으로 잡힌다.
    """
    trimmed, trimmed_outline, removed = p3.drop_unanswerable_pairs(segment, outline)
    if not removed:
        return None

    # 너무 깎이면 꼭지라고 할 수 없다. 그 경우는 드롭이 맞다.
    answers = sum(1 for t in trimmed.turns if t.role == "ANSWER")
    if answers < max(1, config.length.min_pairs):
        return None

    report = p3.verify(trimmed, facts, trimmed_outline, attempt=attempt)
    if not report.passed():
        return None
    return trimmed, report, removed


def _script_loop(
    facts: FactSet,
    outline: dict,
    config: Config,
    providers: StageProviders,
    store: ArtifactStore,
    run: ArticleRun,
    *,
    order: int,
    is_lead: bool,
) -> tuple[Segment | None, ArticleRun]:
    """초안 → 코드검증 → J1 → FAIL이면 재작성. 한도를 넘기면 드롭한다.

    코드 검증을 J1보다 먼저 돌린다. 정답이 결정론적으로 알려진 것에 Judge 호출을
    쓰지 않는다 — 한자나 큰따옴표로 판정 비용을 태울 이유가 없다.
    """
    ref = facts.article_ref
    limit = max(1, config.retry.j1_rewrite)
    p3_provider = providers.for_stage("p3")
    j1_provider = providers.for_stage("j1")

    segment = None
    violations: list = []
    # 어느 게이트가 마지막으로 막았는가. 드롭 사유에 그대로 들어간다 — 코드 검사에서
    # 막힌 것을 "J1 재작성 초과"로 적으면, 호출된 적 없는 심판을 의심하게 된다.
    last_gate = _CODE_GATE
    last_codes: list[str] = []
    #: 직전 시도가 걸린 자리. 같은 자리가 또 걸리면 다시 써도 안 풀린다.
    previous: set[tuple[str, str]] | None = None
    stuck = False
    for attempt in range(1, limit + 1):
        run.attempts = attempt
        if attempt == 1:
            segment, script_report = p3.draft(
                facts, outline, p3_provider, order=order, is_lead=is_lead
            )
        else:
            segment, script_report = p3.rewrite(
                facts,
                outline,
                segment,
                violations,
                p3_provider,
                attempt=attempt,
                max_attempts=limit,
            )
        run.script_reports.append(script_report)
        store.write_model(segment, *store.script_attempt(ref, attempt))
        store.write_json(_findings_json(script_report), *store.script_checks(ref, attempt))

        if not script_report.passed():
            # 코드가 잡은 것. J1을 호출하지 않고 바로 다시 쓴다.
            violations = script_report.violations()
            last_gate = _CODE_GATE
            last_codes = sorted({f.code for f in script_report.hard})
            signature = {(f.code, f.turn_uid) for f in script_report.hard}
            if signature == previous:
                salvaged = _salvage(segment, facts, outline, config, attempt=attempt)
                if salvaged is None:
                    stuck = True
                    break
                segment, script_report, run.salvaged = salvaged
                run.script_reports.append(script_report)
                store.write_model(segment, *store.script_attempt(ref, attempt))
                store.write_json(
                    _findings_json(script_report), *store.script_checks(ref, attempt)
                )
            else:
                previous = signature
                continue

        verdict, j1_report = j1.judge_article(
            facts,
            segment,
            j1_provider,
            gates=config.gates,
            retry=config.retry,
            attempt=attempt,
        )
        run.j1_reports.append(j1_report)
        store.write_model(verdict, *store.j1_attempt(ref, attempt))

        if j1_report.passed():
            return j1.mark_verified(segment, j1_report), run

        violations = j1.violations_from(verdict, skip=j1_report.report_tier_turns)
        last_gate = _J1_GATE
        last_codes = sorted({v.question_id for v in violations})
        signature = {(v.turn_uid, v.span) for v in violations}
        if signature == previous:
            stuck = True
            break
        previous = signature

    detail = f" ({', '.join(last_codes)})" if last_codes else ""
    if stuck:
        # 같은 자리가 같은 이유로 또 걸렸다. 한 번 더 써도 같은 결과이고,
        # 남은 재시도는 돈만 쓴다 — 실측 A03은 3회가 전부 같은 위반이었다.
        run.dropped_reason = (
            f"{last_gate} — 같은 위반 반복{detail} · {run.attempts}회에서 중단 — 사람 검토 큐"
        )
    else:
        run.dropped_reason = f"{last_gate} {limit}회 실패{detail} — 사람 검토 큐"
    return None, run


# ── 에피소드 ──────────────────────────────────────────────────────────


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
    """에피소드 하나를 끝까지 만든다.

    Args:
        articles: 이미 구조화된 기사. 서비스가 사용자 입력 발행일을 들고 있을 때 쓴다.
            없으면 manifest의 `storage_key` 에서 읽는다.
        root: manifest 의 `storage_key` 를 푸는 기준. 붙여넣은 본문이 있는 곳이다.
        voices_root: config 의 참조 음성 경로를 푸는 기준. 기본은 현재 디렉터리다.
            `root` 와 **분리해야 한다** — 본문은 사용자 데이터이고 참조 음성은 레포
            자산이다. 하나로 묶으면 자료를 어디에 두느냐에 따라 음성이 사라진다.
        with_audio: True면 소리까지 만든다. 기본은 계획만 — 대본까지의 검증에
            오디오 라이브러리가 필요해서는 안 된다.
    """
    providers = providers or StageProviders(config.models)
    report = RunReport(run_id=store.run_id, episode_id=manifest.episode_id)
    store.write_model(manifest, "manifest.json")

    # 생성자와 심판이 같으면 검출률이 "판정이 정확하다"가 아니라 "자기편을 들었다"다.
    for generator, judge in DISTINCT_PAIRS:
        providers.assert_distinct(generator, judge)

    loaded = [(a, None) for a in articles] if articles else load_articles(manifest, root=root)
    if not loaded:
        report.stopped_reason = "읽을 자료가 없습니다"
        return EpisodeScript(episode_id=manifest.episode_id, run_id=store.run_id), report

    scorer = _scorer(config)
    ceiling = budget.max_pairs_for_episode(len(loaded))

    for index, (article, ingest_report) in enumerate(loaded, start=1):
        article_run = run_article(
            article,
            manifest.broadcast_date,
            config,
            providers,
            store,
            order=index,
            is_lead=index == 1,
            pairs_ceiling=ceiling,
            scorer=scorer,
        )
        article_run.ingest_report = ingest_report
        report.articles.append(article_run)

    kept = report.kept
    if not kept:
        report.stopped_reason = "통과한 기사가 없습니다"
        return EpisodeScript(episode_id=manifest.episode_id, run_id=store.run_id), report

    # P4a — 기사 드롭이 여기서 확정된다. 브릿지 생성 전이어야 한다.
    merged, report.merge_report = p4.merge(
        [a.article for a in kept if a.article],
        [a.segment for a in kept if a.segment],
        episode_id=manifest.episode_id,
        run_id=store.run_id,
        drop=[a.article_ref for a in report.dropped],
    )
    if not report.merge_report.passed():
        report.stopped_reason = report.merge_report.findings[0].detail
        return merged, report

    # P4b + J2 G — 슬롯 단위다. 조립 전에 돌려야 브릿지 하나만 다시 만들 수 있다.
    slots, verdicts, report.bridge_retries = _bridge_loop(merged, config, providers, store)

    # P4c
    assembled, report.assemble_report = p4.assemble(
        merged, config.program_name, manifest.broadcast_date, bridges=slots
    )
    store.write_model(assembled, *store.merged())
    if not report.assemble_report.passed():
        report.stopped_reason = report.assemble_report.fatal[0].detail
        return assembled, report

    # J2 — G는 위에서 끝냈다. 여기서는 자연스러움과 코드 리포트.
    assembled = j2.mark_verified(assembled, j2.J2Report(episode_id=manifest.episode_id))
    report.j2_report = j2.judge_episode(
        assembled,
        providers.for_stage("j2"),
        with_gate=False,
        attempt=1,
    )
    report.j2_report.bridges = verdicts
    report.j2_report.j1_rewrites = report.j1_rewrites
    report.j2_report.bridge_retries = report.bridge_retries
    store.write_json(report.j2_report.trend_row(), "j2", "report.json")

    # P5 — 전부 코드다. 읽기 변환은 text 에만 하고 parts 원문은 남긴다.
    normalized = p5.normalize(assembled)
    store.write_model(normalized, *store.normalized())

    report.plan = build_plan(
        normalized, voices_from_config(config.tts, root=voices_root or Path.cwd())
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
        from .tts.qwen import cloner_from_config, render

        # 결과를 리포트에 담는다. 건너뛴 이유를 버리면 조용한 실패가 된다 —
        # 두 시간을 기다린 끝에 파일이 없는 것을 알게 되는 종류의 사고다.
        from .tts.loudness import PEAK_CEILING_DB, TARGET_LUFS

        report.tts_result = render(
            report.plan,
            store.root,
            cloner=cloner_from_config(config.tts),
            target_lufs=float(config.tts.get("target_lufs", TARGET_LUFS)),
            peak_ceiling_db=float(config.tts.get("peak_ceiling_db", PEAK_CEILING_DB)),
        )

    report.meta = _meta(manifest, store, report, providers)
    store.write_model(report.meta, "meta.json")
    return normalized, report


def _bridge_loop(
    script: EpisodeScript,
    config: Config,
    providers: StageProviders,
    store: ArtifactStore,
) -> tuple[dict, list, int]:
    """브릿지마다 생성 → G 판정 → FAIL이면 그 슬롯만 다시.

    한도를 넘기면 최소 형태로 폴백한다. 폴백은 파이프라인을 절대 멈추지 않는다 —
    브릿지가 투박한 것이 에피소드가 없는 것보다 낫다.
    """
    limit = max(1, config.retry.j2_bridge)
    p4b = providers.for_stage("p4b")
    gate = providers.for_stage("j2")

    slots: dict = {}
    verdicts: list = []
    retries = 0

    for previous, current in zip(script.segments, script.segments[1:]):
        prev_text = p4.last_reporter_text(previous)
        slot = None
        verdict = None
        for attempt in range(1, limit + 1):
            slot = p4.make_bridge(
                prev_text,
                current.topic_label,
                p4b,
                from_ref=previous.article_ref,
                to_ref=current.article_ref,
            )
            if attempt > 1:
                retries += 1
            verdict = j2.gate_bridge(
                prev_text,
                current.topic_label,
                f"{slot.recap} {slot.bridge}".strip(),
                gate,
                turn_uid=slot.turn_uid,
                attempt=attempt,
            )
            if not verdict.failed() and not _fatal(slot):
                break
        else:
            slot = p4.fallback_slot(previous.article_ref, current.article_ref)

        slots[current.article_ref] = slot
        if verdict is not None:
            verdicts.append(verdict)
        store.write_json(
            {
                "turn_uid": slot.turn_uid,
                "from_ref": slot.from_ref,
                "to_ref": slot.to_ref,
                "recap": slot.recap,
                "bridge": slot.bridge,
                "relation": slot.relation,
                "fallback": slot.fallback,
                "verdict": verdict.verdict if verdict else None,
            },
            *store.bridge(slot.turn_uid),
        )
    return slots, verdicts, retries


def _fatal(slot) -> bool:
    """브릿지 자체가 구조적으로 쓸 수 없는가 (한자·물음표·인과)."""
    return any(f.code in p4.FATAL_CODES for f in slot.findings)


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
    if report.j2_report is not None and report.j2_report.prompt_digest:
        hashes["j2"] = report.j2_report.prompt_digest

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
            p4b_model=model_of("p4b"),
            j1_model=model_of("j1"),
            j2_model=model_of("j2"),
            prompt_hashes=hashes,
        ),
        notes=report.summary(),
    )
