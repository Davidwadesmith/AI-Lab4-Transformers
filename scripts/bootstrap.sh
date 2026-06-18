#!/usr/bin/env bash
set -euo pipefail

ENV_FILE="${1:-}"
if [[ -z "${ENV_FILE}" || ! -f "${ENV_FILE}" ]]; then
  echo "usage: source scripts/bootstrap.sh <env-file>" >&2
  return 2 2>/dev/null || exit 2
fi

set -a
source "${ENV_FILE}"
set +a

export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
VENV_DIR="${VENV_DIR:-.venv}"

if [[ ! -d "${VENV_DIR}" ]]; then
  "${PYTHON_BIN}" -m venv "${VENV_DIR}"
fi

source "${VENV_DIR}/bin/activate"
python -m pip install --upgrade pip wheel

if [[ -n "${TORCH_INSTALL_COMMAND:-}" ]]; then
  bash -lc "${TORCH_INSTALL_COMMAND}"
fi

if [[ "${SKIP_PIP_INSTALL:-0}" != "1" ]]; then
  python -m pip install -r requirements.txt
fi
