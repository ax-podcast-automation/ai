#!/usr/bin/bash
# 핸드오프 §6-A A/B — 런 A(기준점) / 런 B(ICL) 를 같은 입력으로 돌린다.
#
#   sbatch tools/ab_render.sbatch true  r_ab_A_xvec <SRC_RUN>   # A: 음색만. 기준점
#   sbatch tools/ab_render.sbatch false r_ab_B_icl  <SRC_RUN>   # B: ICL
#
# SRC_RUN 은 대본을 가져올 파이프라인 run id 다. 양쪽에 **같은 값**을 줘야 한다 —
# 그 run 의 p5/episode_normalized.json 이 동결된 입력이고, 대본이 바이트 단위로
# 같아야 음성 설정만 남는다. 다르면 비교가 아니라 두 개의 서로 다른 실행일 뿐이다.

#SBATCH -J ax-tts-ab
#SBATCH --gres=gpu:1
# GPU 당 CPU 8 이하. 과할당하면 GPU 가 남아도 남의 job 이 못 들어간다 (공지사항)
#SBATCH --cpus-per-gpu=8
#SBATCH --mem-per-gpu=32G
#SBATCH -t 0-04:00
#SBATCH -o logs/slurm-%A.out
# show-assoc: account=ugrad, qos=qos_jwook2480_2026_2 (동시 8잡 · GPU 8 · MaxWall 6일)
# aurora 의 ugrad 파티션은 debug_ugrad(4시간 상한) / batch_ugrad(무제한) 둘이고
# 노드는 양쪽 다 aurora-g[1-8] 이다. sbatch 는 batch_ 쪽을 쓴다.
# 노드(-w)는 지정하지 않는다 — 비워두면 Slurm 이 파티션 안에서 빈 노드를 고른다.
# 특정 노드가 필요하면 제출할 때 덧붙인다: sbatch -w aurora-g3 tools/ab_render.sbatch …
#SBATCH -p batch_ugrad

set -euo pipefail

XVEC="${1:?x_vector_only_mode 를 true/false 로 주세요}"
RUNID="${2:?출력 run id 를 주세요}"
# 대본을 가져올 run. A/B 양쪽에 같은 값을 줘야 비교가 성립한다.
SRC_RUN="${3:?대본을 가져올 파이프라인 run id 를 주세요}"

# ── 경로 ───────────────────────────────────────────────────────────────────
# 코드·환경은 NAS(/data) 에 둔다. /home 은 설정 파일만이다 (튜토리얼 5-1).
USER_ROOT="/data/${USER}"
REPO="${AX_REPO:-${USER_ROOT}/ai}"
CONDA_ROOT="${USER_ROOT}/miniconda3"
ENV_NAME="${AX_ENV:-ax}"

# 모델 캐시는 NAS 안에 둔다. 설정하지 않으면 ~/.cache 로 가는데 /home 은
# 코드·데이터 저장 금지 구역이고 용량도 작다 (튜토리얼 5-1).
export HF_HOME="${AX_HF_HOME:-${USER_ROOT}/hf}"
NORMALIZED="${AX_NORMALIZED:-${REPO}/runs/${SRC_RUN}/p5/episode_normalized.json}"

# 입력이 없으면 여기서 멈춘다. 없는 채로 들어가면 GPU 를 잡아놓고 죽는다.
if [[ ! -f "${NORMALIZED}" ]]; then
    echo "입력이 없습니다: ${NORMALIZED}" >&2
    exit 2
fi

echo "=============================================================="
echo "job        : ${SLURM_JOB_ID:-?}  node: $(hostname)"
echo "run_id     : ${RUNID}"
echo "x_vector   : ${XVEC}"
echo "repo       : ${REPO}"
echo "대본 run   : ${SRC_RUN}"
echo "입력       : ${NORMALIZED}"
echo "입력 md5   : $(md5sum "${NORMALIZED}" | cut -d' ' -f1)   # A/B 가 같아야 한다"
echo "시작       : $(date -Is)"
echo "=============================================================="

# ── conda ──────────────────────────────────────────────────────────────────
# 한 번도 안 가본 노드에서는 conda 초기화가 안 돼 있다. ~/.bashrc 는 NAS 바깥이라
# 새 노드에서 그대로 쓸 수 없다 (튜토리얼 3-2).
source "${CONDA_ROOT}/etc/profile.d/conda.sh"
conda activate "${ENV_NAME}"
echo "python     : $(which python)"
python -c "import sys; print('version   :', sys.version.split()[0])"

# ── 의존성 ─────────────────────────────────────────────────────────────────
# GPU 를 잡은 뒤에 설치한다. GPU 없이 설치하면 torch 가 CPU 빌드로 깔린다 (튜토리얼 2-2).
# public anaconda 에는 절대 설치하지 않는다 — 위 ENV_NAME 은 private 환경이어야 한다.
nvidia-smi
python - <<'PY'
import torch
print("torch     :", torch.__version__, "| cuda:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("gpu       :", torch.cuda.get_device_name(0))
PY

cd "${REPO}"
if ! python -c "import qwen_tts" 2>/dev/null; then
    echo "--- qwen-tts 가 없어 설치한다 (GPU 노드에서) ---"
    pip install -e '.[tts]'
fi
# 음량 정규화용. 없으면 render 가 RMS 폴백으로 조용히 넘어가서 -19 LUFS 기준이
# 적용되지 않는다. A/B 양쪽에 똑같이 빠지므로 비교 자체는 성립하지만,
# "기준값을 지켰다" 고 말할 수 없게 된다.
if ! python -c "import pyloudnorm" 2>/dev/null; then
    echo "--- pyloudnorm 설치 ---"
    pip install 'pyloudnorm>=0.1.1'
fi

# ── §6-D — 샘플링 파라미터 확인 ────────────────────────────────────────────
# generate_voice_clone() 이 temperature/top_p 를 받는지. 받으면 Best-of-N 과 궁합이
# 좋다. GPU 노드에서 한 줄이라 런 A 때 같이 떠둔다.
echo "=============== §6-D generate_voice_clone 시그니처 ==============="
python - <<'PY' || echo "(시그니처 확인 실패 — 패키지 구조가 다를 수 있다)"
import inspect
from qwen_tts import Qwen3TTSModel
print(inspect.signature(Qwen3TTSModel.generate_voice_clone))
print("--- 파라미터 ---")
for name, p in inspect.signature(Qwen3TTSModel.generate_voice_clone).parameters.items():
    print(f"  {name:24s} default={p.default!r}")
PY
echo "=================================================================="

# ── VRAM 샘플링 ────────────────────────────────────────────────────────────
# 피크는 끝난 뒤에 물어볼 수 없다. 도는 동안 1초마다 받아 적고 최댓값을 취한다.
VRAM_LOG="${REPO}/logs/vram_${RUNID}.csv"
mkdir -p "${REPO}/logs"
nvidia-smi --query-gpu=timestamp,memory.used,memory.total,utilization.gpu \
           --format=csv,noheader,nounits -l 1 > "${VRAM_LOG}" &
VRAM_PID=$!
trap 'kill ${VRAM_PID} 2>/dev/null || true' EXIT

# ── 렌더 ───────────────────────────────────────────────────────────────────
START=$(date +%s)
set +e
python tools/render_from_p5.py \
    --normalized "${NORMALIZED}" \
    --run-id "${RUNID}" \
    --x-vector-only "${XVEC}"
RC=$?
set -e
END=$(date +%s)

kill ${VRAM_PID} 2>/dev/null || true
sleep 1

echo "=============================================================="
echo "렌더 종료 코드 : ${RC}"
echo "벽시계(스크립트): $((END - START))s"
PEAK=$(awk -F',' '{gsub(/ /,"",$2); if ($2+0 > m) m = $2+0} END {print m+0}' "${VRAM_LOG}")
echo "VRAM 피크      : ${PEAK} MiB"
echo "VRAM 샘플 수   : $(wc -l < "${VRAM_LOG}")  (${VRAM_LOG})"
echo "산출물         : ${REPO}/runs/${RUNID}/tts/episode.mp3"
echo "기록           : ${REPO}/runs/${RUNID}/ab_record.json"
echo "종료           : $(date -Is)"
echo "=============================================================="

# VRAM 피크를 기록 파일에도 넣어둔다. 로그와 기록이 따로 놀면 나중에 못 맞춘다.
python - "${REPO}/runs/${RUNID}/ab_record.json" "${PEAK}" "${SLURM_JOB_ID:-}" <<'PY' || true
import json, sys
path, peak, job = sys.argv[1], sys.argv[2], sys.argv[3]
with open(path, encoding="utf-8") as f:
    rec = json.load(f)
rec["vram_peak_mib"] = int(float(peak))
rec["slurm_job_id"] = job
with open(path, "w", encoding="utf-8") as f:
    json.dump(rec, f, ensure_ascii=False, indent=2)
print("ab_record.json 에 VRAM 피크를 기록했다:", peak, "MiB")
PY

exit ${RC}
