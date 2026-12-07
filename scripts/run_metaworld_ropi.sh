#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TASK_NAME="${1:-plate-slide-v2}"
DATA_DIR="${ROOT_DIR}/data/metaworld_ropi/${TASK_NAME}"
export ENV_NAME="${ENV_NAME:-metaworld_ropi}"
export EXPERT_DATASET="${DATA_DIR}/expert_demos.pkl"

if [ ! -f "${EXPERT_DATASET}" ]; then
  echo "ROPI | env: metaworld; stage: error; missing expert dataset: ${EXPERT_DATASET}" >&2
  exit 1
fi

exec bash "${ROOT_DIR}/code/metaworld_ropi/run_metaworld_ropi.sh" "${TASK_NAME}"
