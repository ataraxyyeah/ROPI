#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TASK_NAME="${1:-plate-slide-v2}"
ENV_NAME="${ENV_NAME:-metaworld_ropi}"
OBS_TYPE="${OBS_TYPE:-pixels}"
SEED="${SEED:-1}"
NUM_TRAIN_FRAMES="${NUM_TRAIN_FRAMES:-2000000}"
NUM_SEED_FRAMES="${NUM_SEED_FRAMES:-12000}"
AGENT_TRAJ_BATCH="${AGENT_TRAJ_BATCH:-1}"
EXPERT_TRAJ_BATCH="${EXPERT_TRAJ_BATCH:-1}"
NUM_EVAL_EPISODES="${NUM_EVAL_EPISODES:-10}"
EVAL_EVERY_OUTER="${EVAL_EVERY_OUTER:-10}"
EXPERT_DATASET="${EXPERT_DATASET:-${SCRIPT_DIR}/IL/expert_demos/${TASK_NAME}/expert_demos.pkl}"

if [ ! -f "${EXPERT_DATASET}" ]; then
  echo "ROPI | env: metaworld; stage: error; missing expert dataset: ${EXPERT_DATASET}" >&2
  exit 1
fi

if command -v conda >/dev/null 2>&1; then
  CONDA_BASE="$(conda info --base)"
  # shellcheck disable=SC1091
  source "${CONDA_BASE}/etc/profile.d/conda.sh"
  conda activate "${ENV_NAME}"
fi

export MKL_SERVICE_FORCE_INTEL="${MKL_SERVICE_FORCE_INTEL:-1}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export MUJOCO_PY_MUJOCO_PATH="${MUJOCO_PY_MUJOCO_PATH:-${HOME}/.mujoco/mujoco210}"
export LD_LIBRARY_PATH="${MUJOCO_PY_MUJOCO_PATH}/bin:${LD_LIBRARY_PATH:-}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-${SCRIPT_DIR}/.mplconfig}"
export WANDB_MODE="${WANDB_MODE:-offline}"
mkdir -p "${MPLCONFIGDIR}"

cd "${SCRIPT_DIR}/IL"
python train_metaworld_ropi.py \
  --suite metaworld \
  --task_name "${TASK_NAME}" \
  --obs_type "${OBS_TYPE}" \
  --expert_dataset "${EXPERT_DATASET}" \
  --reward_branch ropi \
  --lamda1 50 \
  --lamda2 0.1 \
  --max_iter 50 \
  --ropi_sigma 1.0 \
  --num_demos 1 \
  --num_train_frames "${NUM_TRAIN_FRAMES}" \
  --num_seed_frames "${NUM_SEED_FRAMES}" \
  --agent_traj_batch "${AGENT_TRAJ_BATCH}" \
  --expert_traj_batch "${EXPERT_TRAJ_BATCH}" \
  --num_eval_episodes "${NUM_EVAL_EPISODES}" \
  --eval_every_outer "${EVAL_EVERY_OUTER}" \
  --no_wandb \
  --no_save_eval_video \
  ${EXTRA_ARGS:-}
