#!/usr/bin/bash
# 아나운서 1인 에피소드 합성 — VOU 데모.
#
#   sbatch tools/single_anchor.sbatch <출력 run_id> [대본 json] [takes]
#   sbatch tools/single_anchor.sbatch r_vou_demo3_v1
#
# 참조 음성은 레포에 넣지 않는다(.gitignore /refs/). 미리 refs/ 에 둔다:
#   refs/announcer_kimdahee_A.wav   (19.4 s, 48 kHz 모노 24bit)
#   refs/announcer_kimdahee_A.txt   (그 구간의 정확한 전사)

#SBATCH -J ax-tts-vou
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem-per-gpu=32G
#SBATCH -t 0-02:00
#SBATCH -o logs/slurm-%A.out
#SBATCH -p batch_ugrad

set -euo pipefail

RUNID="${1:?출력 run id 를 주세요}"
USER_ROOT="/data/${USER}"
REPO="${AX_REPO:-${USER_ROOT}/ai}"
SCRIPT_JSON="${2:-${REPO}/episodes/vou_demo_3articles/script.json}"
TAKES="${3:-2}"
REF="${AX_REF:-${REPO}/refs/announcer_kimdahee_A.wav}"
REF_TXT="${AX_REF_TXT:-${REF%.wav}.txt}"
CONDA_ROOT="${USER_ROOT}/miniconda3"
ENV_NAME="${AX_ENV:-ax}"
export HF_HOME="${AX_HF_HOME:-${USER_ROOT}/hf}"

for f in "${SCRIPT_JSON}" "${REF}" "${REF_TXT}"; do
    [[ -f "$f" ]] || { echo "없음: $f" >&2; exit 2; }
done

echo "job ${SLURM_JOB_ID:-?} @ $(hostname) · run ${RUNID} · takes ${TAKES}"
echo "대본 md5 : $(md5sum "${SCRIPT_JSON}" | cut -d' ' -f1)"
echo "참조 md5 : $(md5sum "${REF}" | cut -d' ' -f1)"

source "${CONDA_ROOT}/etc/profile.d/conda.sh"
conda activate "${ENV_NAME}"
cd "${REPO}"
python -c "import qwen_tts" 2>/dev/null || pip install -e '.[tts]'
python -c "import pyloudnorm" 2>/dev/null || pip install 'pyloudnorm>=0.1.1'
mkdir -p logs

python tools/render_single_anchor.py synth \
    --script "${SCRIPT_JSON}" \
    --ref "${REF}" \
    --ref-text-file "${REF_TXT}" \
    --run-id "${RUNID}" \
    --takes "${TAKES}"

echo "산출물: ${REPO}/runs/${RUNID}/tts/episode_take1.mp3"
