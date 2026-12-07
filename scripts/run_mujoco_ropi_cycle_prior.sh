#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_NAME="${1:-Hopper-v2}"
EXPERTS_PATH="${ROOT_DIR}/data/mujoco_expert_trajectories/${ENV_NAME}/expert_demos.pkl"

if [ ! -f "${EXPERTS_PATH}" ]; then
  echo "ROPI | env: mujoco; stage: error; missing expert dataset: ${EXPERTS_PATH}" >&2
  exit 1
fi

cd "${ROOT_DIR}/code/MuJoCo_ropi_cycle_prior"
mkdir -p results trajs videos timing

exec python main.py \
  --env_name "${ENV_NAME}" \
  --experts_path "${EXPERTS_PATH}" \
  --reward_branch ropi_cycle_prior \
  --batch_size "${BATCH_SIZE:-512}" \
  --policy_noise "${POLICY_NOISE:-0.1}" \
  --seed "${SEED:-0}" \
  --tau "${TAU:-0.003}" \
  --expl_noise "${EXPL_NOISE:-0.4}" \
  --discount "${DISCOUNT:-0.90}" \
  --reward_scale "${REWARD_SCALE:-5.0}" \
  --pol_updates "${POL_UPDATES:-1000}" \
  --critic_lr "${CRITIC_LR:-1e-4}" \
  --actor_lr "${ACTOR_LR:-1e-4}" \
  --critic_clip "${CRITIC_CLIP:-25.0}" \
  --max_timesteps "${MAX_TIMESTEPS:-1e6}" \
  --max_iter "${SINKHORN_MAX_ITER:-20000}" \
  --actor_clip "${ACTOR_CLIP:-0.0}" \
  --n_demos "${N_DEMOS:-1}" \
  --lamda1 "${LAMDA1:-0.01}" \
  --lamda2 "${LAMDA2:-0.01}" \
  --ropi_sigma "${ROPI_SIGMA:-1.0}" \
  --cycle_prior_period "${CYCLE_PRIOR_PERIOD:-0}" \
  --cycle_prior_min_period "${CYCLE_PRIOR_MIN_PERIOD:-20}" \
  --cycle_prior_max_period "${CYCLE_PRIOR_MAX_PERIOD:-500}" \
  --std_clip "${STD_CLIP:-0.33}" \
  --aug_time \
  --clip_state \
  --no_wandb \
  --no_save_video \
  ${EXTRA_ARGS:-}
