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
PYTHON_BIN="${PYTHON_BIN:-python3.10}"
VENV_DIR="${VENV_DIR:-.venv}"
USE_UV="${USE_UV:-1}"
UV_PYTHON="${UV_PYTHON:-3.10}"

ensure_uv() {
  if command -v uv >/dev/null 2>&1; then
    return 0
  fi
  echo "uv not found; installing uv into the current user environment"
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="${HOME}/.local/bin:${HOME}/.cargo/bin:${PATH}"
  command -v uv >/dev/null 2>&1
}

if [[ ! -d "${VENV_DIR}" ]]; then
  if [[ "${USE_UV}" == "1" ]]; then
    ensure_uv
    uv python install "${UV_PYTHON}"
    uv venv --python "${UV_PYTHON}" "${VENV_DIR}"
  else
    if ! command -v "${PYTHON_BIN}" >/dev/null 2>&1; then
      echo "Python executable '${PYTHON_BIN}' was not found. Set PYTHON_BIN=python3.10/python3.11 or set USE_UV=1 in ${ENV_FILE}." >&2
      exit 2
    fi
    "${PYTHON_BIN}" -m venv "${VENV_DIR}"
  fi
fi

source "${VENV_DIR}/bin/activate"
PY_MINOR="$(python - <<'PY'
import sys
print(f"{sys.version_info.major}.{sys.version_info.minor}")
PY
)"
if [[ "${ALLOW_UNTESTED_PYTHON:-0}" != "1" && "${PY_MINOR}" != "3.10" && "${PY_MINOR}" != "3.11" ]]; then
  echo "Unsupported Python ${PY_MINOR}. Use Python 3.10/3.11 for stable torch/transformers/deepspeed installs, or set ALLOW_UNTESTED_PYTHON=1." >&2
  echo "If this venv was already created with the wrong Python, remove it first: rm -rf ${VENV_DIR}" >&2
  exit 2
fi
python -m pip install --upgrade pip wheel

if [[ -n "${TORCH_INSTALL_COMMAND:-}" ]]; then
  bash -lc "${TORCH_INSTALL_COMMAND}"
fi

if [[ "${SKIP_PIP_INSTALL:-0}" != "1" ]]; then
  if [[ "${USE_UV}" == "1" ]] && command -v uv >/dev/null 2>&1; then
    uv pip install -r requirements.txt
  else
    python -m pip install -r requirements.txt
  fi
fi
