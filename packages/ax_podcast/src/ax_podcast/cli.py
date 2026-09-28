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
    Config.load(args.config)
    raise SystemExit("파이프라인 미구현 — 단계 스텁부터 채울 것 (docs/roadmap.md)")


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
    p.set_defaults(func=cmd_run)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
