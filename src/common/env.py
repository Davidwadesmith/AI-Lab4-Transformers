from __future__ import annotations

import os
from pathlib import Path


def _strip_quotes(value: str) -> str:
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
        return value[1:-1]
    return value


def load_env(path: str | Path, *, update_os: bool = True) -> dict[str, str]:
    env: dict[str, str] = {}
    env_path = Path(path)
    if not env_path.exists():
        raise FileNotFoundError(f"env file not found: {env_path}")
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        env[key.strip()] = os.path.expandvars(_strip_quotes(value))
    if update_os:
        os.environ.update(env)
    return {**os.environ, **env}


def get_bool(env: dict[str, str], key: str, default: bool = False) -> bool:
    value = env.get(key)
    if value is None or value == "":
        return default
    return value.strip().lower() in {"1", "true", "yes", "y", "on"}


def get_int(env: dict[str, str], key: str, default: int) -> int:
    value = env.get(key, "").strip()
    return int(value) if value else default


def get_float(env: dict[str, str], key: str, default: float) -> float:
    value = env.get(key, "").strip()
    return float(value) if value else default


def get_path(env: dict[str, str], key: str, default: str) -> Path:
    return Path(env.get(key, default)).expanduser()
