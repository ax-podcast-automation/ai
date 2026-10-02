"""파이프라인 CLI.

웹 없이 파이프라인을 돌릴 수 있어야 한다. 캘리브레이션 숫자는 수백 번 돌려야
나오는데, 그때마다 서버를 띄워야 하면 실험 속도가 죽는다.

    python -m ax_podcast estimate --sources 4
    python -m ax_podcast schema --out schemas/
    python -m ax_podcast run --manifest manifest.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import Config
from .text import budget


def cmd_estimate(args: argparse.Namespace) -> int:
    """길이 예상. 팩트카드 수를 주면 정확히, 자료 수만 주면 범위로."""
    if args.facts:
        counts = [(f"A{i + 1:02d}", n) for i, n in enumerate(args.facts)]
        plan = budget.plan_episode(counts)
        print(f"에피소드 예상: {plan.human_duration()}  ({plan.chars:,}자)")
        for s in plan.segments:
            print(
                f"  {s.article_ref}  팩트 {s.fact_count:2d}장 → Q&A {s.pairs}쌍"
                f"  {s.chars:,}자  {round(s.seconds)}초"
            )
        if msg := plan.advice():
            print(f"\n  ⚠ {msg}")
    else:
        lo, hi = budget.estimate_before_p1(args.sources)
        print(f"자료 {args.sources}건 → 예상 {round(lo / 60)}~{round(hi / 60)}분")
    return 0


def cmd_schema(args: argparse.Namespace) -> int:
    """계약에서 JSON Schema를 생성한다. 손으로 쓴 스키마와 어긋날 여지를 없앤다."""
    from . import contracts

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    models = {
        "manifest": contracts.Manifest,
        "article": contracts.Article,
        "fact_set": contracts.FactSet,
        "episode_script": contracts.EpisodeScript,
        "article_verdict": contracts.ArticleVerdict,
        "run_meta": contracts.RunMeta,
    }
    for name, model in models.items():
        p = out / f"{name}.schema.json"
        p.write_text(
            json.dumps(model.model_json_schema(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"  {p}")
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    """파이프라인 실행. 서버 없이 돌아야 캘리브레이션 실험 속도가 유지된다."""
    from .contracts import Manifest, new_run_id
    from .pipeline import run_episode
    from .providers import StageProviders
    from .run.store import ArtifactStore

    config = Config.load(args.config)
    manifest = Manifest.model_validate_json(
        Path(args.manifest).read_text(encoding="utf-8")
    )

    models = dict(config.models)
    if args.rehearse:
        # 키 없이 에피소드 하나를 끝까지 뽑는다. 배관이 끊긴 자리가 즉시 드러나고,
        # P5a 가 숫자를 맞게 읽는지 소리로 들어볼 대본이 나온다.
        # 캘리브레이션 숫자는 여기서 나오지 않는다.
        models = {stage: f"rehearsal:rehearsal-{stage}" for stage in models}

    store = ArtifactStore(args.runs_dir or config.runs_dir, args.run_id or new_run_id())
    script, report = run_episode(
        manifest,
        config,
        store,
        providers=StageProviders(models),
        root=args.root,
        voices_root=args.voices_root,
        with_audio=args.audio,
    )

    print(f"run_id: {store.run_id}")
    print(f"산출물: {store.root}")
    print(f"결과:   {report.summary()}")
    for article in report.articles:
        print(f"  {article.summary()}")
    if report.tts_result is not None and not report.tts_result.rendered:
        print(f"  TTS 건너뜀: {report.tts_result.skipped_reason}")
    if report.plan and report.plan.warnings:
        print("  TTS 경고:")
        for warning in report.plan.warnings:
            print(f"    - {warning}")
    if args.print_script:
        print()
        for turn in script.all_turns():
            who = "앵커  " if turn.speaker == "ANCHOR" else "리포터"
            print(f"{who} {turn.text}\n")
    return 0 if report.passed() else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ax_podcast", description="둥실둥실 파이프라인")
    parser.add_argument("--config", default=None)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("estimate", help="에피소드 길이 예상")
    p.add_argument("--sources", type=int, default=4, help="자료 건수")
    p.add_argument("--facts", type=int, nargs="*", help="기사별 팩트카드 수")
    p.set_defaults(func=cmd_estimate)

    p = sub.add_parser("schema", help="계약에서 JSON Schema 생성")
    p.add_argument("--out", default="schemas")
    p.set_defaults(func=cmd_schema)

    p = sub.add_parser("run", help="파이프라인 실행")
    p.add_argument("--manifest", required=True)
    p.add_argument("--runs-dir", default=None, help="산출물 루트 (기본: config)")
    p.add_argument("--run-id", default=None, help="이어서 돌릴 run_id")
    p.add_argument("--root", default=".", help="manifest storage_key 의 기준 (붙여넣은 본문)")
    p.add_argument(
        "--voices-root",
        default=None,
        help="config 참조 음성 경로의 기준 (기본: 현재 디렉터리). --root 와 다르다",
    )
    p.add_argument(
        "--rehearse",
        action="store_true",
        help="API 키 없이 끝까지 돌린다. 배선·아티팩트·P5a 확인용. 품질 판단 금지",
    )
    p.add_argument("--audio", action="store_true", help="TTS로 소리까지 만든다")
    p.add_argument("--print-script", action="store_true", help="완성 대본을 출력한다")
    p.set_defaults(func=cmd_run)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
