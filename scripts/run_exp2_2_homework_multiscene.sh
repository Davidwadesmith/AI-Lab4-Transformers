#!/usr/bin/env bash
set -euo pipefail

ENV_FILE="${1:-configs/exp2_2.env}"
source scripts/bootstrap.sh "${ENV_FILE}"
python -m src.exp2_2_sft.main --env "${ENV_FILE}" --homework multiscene
