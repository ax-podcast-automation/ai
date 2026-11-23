#!/usr/bin/env python
"""아나운서 1인 진행 에피소드를 렌더한다. VOU 협업 데모용.

왜 따로 두나 — 파이프라인 계약(EpisodeScript)은 앵커–기자 대담 전제다. 화자가
하나뿐이면 `render_groups` 가 전체를 **클립 하나**로 묶는데, 2~3분을 한 번에 생성하면
장문 드리프트·조기 종료 위험이 커진다. 그래서 **문단 단위**로 끊는다. 문장 단위로
쪼개지 않는다는 기존 원칙(plan.py)은 그대로 지킨다 — 문단 안에서는 한 번에 넘긴다.

음량 보정·참조 변환은 기존 모듈(`tts.loudness`, `tts.qwen`)을 그대로 쓴다.

    # GPU 노드에서 합성 (클립마다 후보 --takes 개)
    python tools/render_single_anchor.py synth \
        --script episodes/vou_demo_3articles/script.json \
        --ref ../private_assets/refs/announcer_kimdahee_A.wav \
        --ref-text-file ../private_assets/refs/announcer_kimdahee_A.txt \
        --run-id r_vou_demo3_v1 --takes 2

    # GPU 없이 후보를 골라 다시 조립 (기본은 전부 take 1)
    python tools/render_single_anchor.py assemble --run-id r_vou_demo3_v1 \
        --pick 04_a2_lead=2
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from ax_podcast.tts import loudness  # noqa: E402

SPEAKER = "ANNOUNCER"
DEFAULT_MODEL = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"


def _pause_after(clips: list[dict], index: int, pause: dict) -> int:
    """클립 뒤 묵음(ms). 오프닝 뒤·클로징 앞·기사 경계는 길게, 같은 기사 안은 짧게, 마지막은 0.

    값은 감으로 정한 초기값이다 (레퍼런스 방송 실측 전). script.json 에서 바꾼다.
    """
    if index == len(clips) - 1:
        return 0
    here, nxt = clips[index], clips[index + 1]
    if here["kind"] == "OPENING":
        return int(pause["after_opening"])
    if nxt["kind"] == "CLOSING":
        return int(pause["before_closing"])
    if here.get("article") and here.get("article") == nxt.get("article"):
        return int(pause.get("within_article", pause.get("between_paragraphs", 500)))
    return int(pause.get("between_articles", pause.get("between_paragraphs", 1000)))


def synth(args: argparse.Namespace) -> int:
    import numpy as np
    import soundfile as sf

    from ax_podcast.tts.qwen import QwenVoiceCloner, prepare_reference

    ep = json.loads(args.script.read_text(encoding="utf-8"))
    clips = ep["clips"]
    missing = [c["id"] for c in clips if not c.get("tts_text")]
    if missing:
        raise SystemExit(f"tts_text 가 없는 클립: {missing} — P5a 를 먼저 돌리세요")

    ref_text = args.ref_text_file.read_text(encoding="utf-8").strip() if args.ref_text_file else None
    if not args.x_vector_only and not ref_text:
        raise SystemExit("ICL 모드에는 --ref-text-file 이 필요합니다 (참조 음성의 정확한 전사)")

    out = args.runs_dir / args.run_id
    tts_dir = out / "tts"
    tts_dir.mkdir(parents=True, exist_ok=True)
    ref16 = prepare_reference(args.ref, tts_dir / "ref_announcer.wav")

    cloner = QwenVoiceCloner(
        model=args.model,
        language="Korean",
        x_vector_only_mode=args.x_vector_only,
        ref_texts={SPEAKER: ref_text} if ref_text else {},
    )

    print("=" * 72, flush=True)
    print(f"run_id   : {args.run_id}\nscript   : {args.script}\nref      : {args.ref}")
    print(f"model    : {args.model}\nmode     : {'x-vector' if args.x_vector_only else 'ICL'}")
    print(f"clips    : {len(clips)} × takes {args.takes}")
    print("=" * 72, flush=True)

    started = time.monotonic()
    rate = None
    produced: dict[str, list[str]] = {}
    for c in clips:
        for k in range(1, args.takes + 1):
            t0 = time.monotonic()
            wav, sr = cloner.synthesize(c["tts_text"], ref16, speaker=SPEAKER)
            wav = np.asarray(wav, dtype="float32").reshape(-1)
            rate = rate or sr
            path = tts_dir / f"{c['id']}_take{k}.raw.wav"
            # 합성 직후에 쓴다. 중간에 죽어도 만든 것은 남는다.
            sf.write(str(path), wav, sr)
            produced.setdefault(c["id"], []).append(path.name)
            print(f"  {c['id']} take{k}: {len(wav) / sr:5.1f}s  ({time.monotonic() - t0:.0f}s 소요)", flush=True)
    elapsed = time.monotonic() - started

    record = {
        "run_id": args.run_id,
        "episode_id": ep["episode_id"],
        "script": str(args.script),
        "ref": str(args.ref),
        "ref_text": ref_text,
        "model": args.model,
        "x_vector_only_mode": args.x_vector_only,
        "takes": args.takes,
        "device": cloner.device,
        "elapsed_seconds": round(elapsed, 1),
        "clips": [{"id": c["id"], "kind": c["kind"], "article": c.get("article"), "tts_text": c["tts_text"]} for c in clips],
        "pause_ms": ep["pause_ms"],
        "raw_files": produced,
        "sample_rate": rate,
    }
    (out / "record.json").write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"합성 끝: {elapsed:.0f}s · device={cloner.device}", flush=True)

    args.pick = []
    return assemble(args)


def assemble(args: argparse.Namespace) -> int:
    """raw 후보에서 하나씩 골라 음량을 맞추고 이어 붙인다. GPU 불필요."""
    import numpy as np
    import soundfile as sf

    out = args.runs_dir / args.run_id
    tts_dir = out / "tts"
    record = json.loads((out / "record.json").read_text(encoding="utf-8"))
    picks = {}
    for item in args.pick or []:
        cid, _, k = item.partition("=")
        picks[cid] = int(k)

    clips = record["clips"]
    waves, rate = [], None
    for c in clips:
        k = picks.get(c["id"], 1)
        wav, sr = sf.read(str(tts_dir / f"{c['id']}_take{k}.raw.wav"), dtype="float32")
        rate = rate or sr
        waves.append(wav)

    report = loudness.match_clips(waves, rate, target_lufs=args.target_lufs)
    pieces = []
    for i, wav in enumerate(waves):
        pieces.append(wav)
        ms = _pause_after(clips, i, record["pause_ms"])
        if ms:
            pieces.append(np.zeros(int(rate * ms / 1000), dtype="float32"))
    episode = loudness.finalize(
        np.concatenate(pieces), rate, report,
        target_lufs=args.target_lufs, peak_ceiling_db=args.peak_ceiling_db,
    )

    tag = "_".join(f"{c}{k}" for c, k in sorted(picks.items())) or "take1"
    wav_path = tts_dir / f"episode_{tag}.wav"
    mp3_path = tts_dir / f"episode_{tag}.mp3"
    sf.write(str(wav_path), episode, rate)
    sf.write(str(mp3_path), episode, rate)
    print(f"조립: {len(episode) / rate:.1f}s · {report.summary()}")
    print(f"→ {mp3_path}")
    return 0


def normalize(args: argparse.Namespace) -> int:
    """text → tts_text. reading_rules 치환 후 레포 P5a(normalize_numbers). 대본을 고치면 다시 돌린다."""
    import re

    from ax_podcast.stages.p5_normalize import normalize_numbers

    ep = json.loads(args.script.read_text(encoding="utf-8"))
    leftovers = 0
    for c in ep["clips"]:
        t = c["text"]
        for src, dst in ep.get("reading_rules", {}).items():
            t = t.replace(src, dst)
        c["tts_text"] = normalize_numbers(t)
        left = re.findall(r"[A-Za-z0-9%&~·()\[\]]+", c["tts_text"])
        leftovers += len(left)
        n_chars = len(re.sub(r"\s", "", c["tts_text"]))
        print(f"[{c['id']}] {n_chars}자" + (f"  ⚠ 남은 문자 {left}" if left else ""))
    args.script.write_text(json.dumps(ep, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print("⚠ 남은 영문·숫자·기호가 있다 — reading_rules 에 추가할 것" if leftovers else "OK — 남은 영문·숫자·기호 없음")
    return 1 if leftovers else 0


def main() -> int:
    ap = argparse.ArgumentParser(description="아나운서 1인 에피소드 렌더")
    sub = ap.add_subparsers(dest="cmd", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--run-id", required=True)
    common.add_argument("--runs-dir", type=Path, default=REPO / "runs")
    common.add_argument("--target-lufs", type=float, default=loudness.TARGET_LUFS)
    common.add_argument("--peak-ceiling-db", type=float, default=loudness.PEAK_CEILING_DB)

    s = sub.add_parser("synth", parents=[common])
    s.add_argument("--script", type=Path, required=True)
    s.add_argument("--ref", type=Path, required=True)
    s.add_argument("--ref-text-file", type=Path)
    s.add_argument("--model", default=DEFAULT_MODEL)
    s.add_argument("--x-vector-only", action="store_true", help="음색만. 기본은 ICL")
    s.add_argument("--takes", type=int, default=2, help="클립마다 후보 수")

    a = sub.add_parser("assemble", parents=[common])
    a.add_argument("--pick", action="append", help="클립id=take번호 (예: 03_background=2)")

    n = sub.add_parser("normalize", help="text → tts_text (P5a)")
    n.add_argument("--script", type=Path, required=True)

    args = ap.parse_args()
    return {"synth": synth, "assemble": assemble, "normalize": normalize}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
