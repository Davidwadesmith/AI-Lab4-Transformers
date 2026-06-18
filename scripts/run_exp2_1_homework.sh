#!/usr/bin/env bash
set -euo pipefail

ENV_FILE="${1:-configs/exp2_1.env}"
source scripts/bootstrap.sh "${ENV_FILE}"
python -m src.exp2_1_prompt.main --env "${ENV_FILE}" --homework
