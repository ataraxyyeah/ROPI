#!/usr/bin/env bash
set -euo pipefail

export NUM_TRAIN_FRAMES="${NUM_TRAIN_FRAMES:-20000}"
export NUM_SEED_FRAMES="${NUM_SEED_FRAMES:-1000}"
export AGENT_TRAJ_BATCH="${AGENT_TRAJ_BATCH:-1}"
export EXPERT_TRAJ_BATCH="${EXPERT_TRAJ_BATCH:-1}"
export NUM_EVAL_EPISODES="${NUM_EVAL_EPISODES:-10}"
export EVAL_EVERY_OUTER="${EVAL_EVERY_OUTER:-5}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec bash "${SCRIPT_DIR}/run_metaworld_ropi.sh" "${1:-plate-slide-v2}"
