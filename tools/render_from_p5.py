#!/usr/bin/env python
"""저장된 P5 출력으로 TTS만 다시 돌린다. A/B 비교용.

왜 이게 필요한가 — `run_episode` 에는 재개 경로가 없다. `--run-id` 를 줘도 P1~P5 를
LLM 으로 다시 돌리므로 같은 기사를 넣어도 대본이 달라진다. 그 상태로 전/후를 비교하면
음성이 바뀐 것인지 텍스트가 바뀐 것인지 구분할 수 없다.

`p5/episode_normalized.json` 하나를 고정 입력으로 쓰면 대본이 바이트 단위로 같아지고,
남는 변수는 TTS 설정뿐이다. 핸드오프 §6-A 의 A/B 가 성립하는 조건이다.

    python tools/render_from_p5.py \
        --normalized runs/r_20261003T0011_22c2/p5/episode_normalized.json \
        --run-id r_ab_A_xvec --x-vector-only true
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from ax_podcast.config import Config  # noqa: E402
from ax_podcast.contracts.script import EpisodeScript  # noqa: E402
from ax_podcast.tts import loudness  # noqa: E402
from ax_podcast.tts.plan import build_plan  # noqa: E402
from ax_podcast.tts.qwen import cloner_from_config, render, voices_from_config  # noqa: E402


def _bool(value: str) -> bool:
    if value.lower() in ("true", "1", "yes", "on"):
        return True
    if value.lower() in ("false", "0", "no", "off"):
        return False
    raise argparse.ArgumentTypeError(f"true/false 로 주세요: {value}")


def main() -> int:
    ap = argparse.ArgumentParser(description="저장된 P5 출력으로 TTS만 렌더한다")
    ap.add_argument("--normalized", required=True, type=Path, help="p5/episode_normalized.json")
    ap.add_argument("--run-id", required=True, help="출력 run id. A/B 를 구분한다")
    ap.add_argument("--runs-dir", type=Path, default=REPO / "runs", help="출력 루트")
    ap.add_argument("--config", type=Path, default=None, help="프리셋 (기본: default.yaml)")
    ap.add_argument(
        "--voices-root",
        type=Path,
        default=REPO,
        help="config 참조 음성 경로의 기준. 기본은 레포 루트 — refs/ 가 거기 있다",
    )
    # A/B 토글. config 를 고쳐서 돌리면 어느 설정으로 돈 run 인지 나중에 알 수 없다.
    ap.add_argument(
        "--x-vector-only",
        type=_bool,
        default=None,
        help="true=음색만(기준점) / false=ICL. 생략하면 config 값을 쓴다",
    )
    args = ap.parse_args()

    config = Config.load(args.config)
    tts = dict(config.tts)

    if args.x_vector_only is not None:
        tts["x_vector_only_mode"] = args.x_vector_only

    script = EpisodeScript.model_validate_json(args.normalized.read_text(encoding="utf-8"))
    voices = voices_from_config(tts, root=args.voices_root)
    plan = build_plan(script, voices, pause_ms=tts.get("pause_ms"))

    out_dir = args.runs_dir / args.run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    # pipeline.py 의 with_audio 블록을 우회하므로 음량 값을 여기서 명시적으로 넘긴다.
    # 빠뜨리면 render 의 기본값으로 조용히 돌아간다 — 값은 같아도 경로가 달라지면
    # 나중에 "그때 어느 값으로 돌았나" 에 답할 수 없다.
    target_lufs = float(tts.get("target_lufs", loudness.TARGET_LUFS))
    peak_ceiling_db = float(tts.get("peak_ceiling_db", loudness.PEAK_CEILING_DB))

    print("=" * 72, flush=True)
    print(f"run_id            : {args.run_id}")
    print(f"입력              : {args.normalized}")
    print(f"episode_id        : {script.episode_id} (원본 run: {script.run_id})")
    print(f"model             : {tts.get('model')}")
    print(f"x_vector_only_mode: {tts.get('x_vector_only_mode')}")
    print(f"ref_texts         : {sorted((tts.get('ref_texts') or {}).keys())}")
    print(f"voices            : {voices}")
    print(f"target_lufs       : {target_lufs} / peak_ceiling_db: {peak_ceiling_db}")
    print(f"계획              : {plan.summary()}")
    print(f"클립 수           : {len(plan.clips)}")
    # 경고를 요약하지 않고 전문을 남긴다. 비어 있다는 사실 자체가 기록이다.
    print(f"plan.warnings ({len(plan.warnings)}건): {plan.warnings}")
    print("=" * 72, flush=True)

    cloner = cloner_from_config(tts)
    started = time.monotonic()
    result = render(
        plan,
        out_dir,
        cloner=cloner,
        target_lufs=target_lufs,
        peak_ceiling_db=peak_ceiling_db,
    )
    elapsed = time.monotonic() - started

    print("=" * 72)
    print(f"TTS 벽시계 시간   : {elapsed:.1f}s ({elapsed / 60:.1f}분)")
    print(f"device            : {result.device}")
    print(f"rendered          : {result.rendered}")
    print(f"TTSResult.summary : {result.summary()}")
    print(f"episode_path      : {result.episode_path}")
    print("=" * 72, flush=True)

    # 사람이 로그를 읽지 않아도 [7] 정리를 기계로 할 수 있게 같은 값을 JSON 으로 남긴다.
    (out_dir / "ab_record.json").write_text(
        json.dumps(
            {
                "run_id": args.run_id,
                "episode_id": script.episode_id,
                "source_run_id": script.run_id,
                "normalized_input": str(args.normalized),
                "model": tts.get("model"),
                "x_vector_only_mode": tts.get("x_vector_only_mode"),
                "target_lufs": target_lufs,
                "peak_ceiling_db": peak_ceiling_db,
                "calls": plan.calls,
                "chars": plan.chars,
                "seconds": round(plan.seconds, 1),
                "clips": len(plan.clips),
                "warnings": plan.warnings,
                "elapsed_seconds": round(elapsed, 1),
                "device": result.device,
                "rendered": result.rendered,
                "summary": result.summary(),
                "episode_path": str(result.episode_path) if result.episode_path else None,
                "skipped_reason": result.skipped_reason,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    # 합성이 건너뛰어졌는데 0 으로 끝나면 sbatch 로그를 안 읽고 성공으로 오해한다.
    return 0 if result.rendered else 1


if __name__ == "__main__":
    raise SystemExit(main())
