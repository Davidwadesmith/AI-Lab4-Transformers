#!/usr/bin/env bash
set -euo pipefail

ENV_FILE="${1:-configs/exp2_2.env}"
source scripts/bootstrap.sh "${ENV_FILE}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
python -m src.exp2_2_sft.main --env "${ENV_FILE}"
