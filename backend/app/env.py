"""Load backend/.env and name the keys this project actually reads."""

from __future__ import annotations

import os
import sys
from pathlib import Path

ENV_KEYS = (
    "OPENAI_API_KEY",
    "OPENAI_MODEL",
    "LANGFUSE_PUBLIC_KEY",
    "LANGFUSE_SECRET_KEY",
    "LANGFUSE_BASE_URL",
    "LANGFUSE_TRACING_ENVIRONMENT",
)


def load_local_env(path: Path | None = None) -> None:
    """Copy missing keys from backend/.env into the process environment.

    Existing process values win.  Pytest stays isolated unless a test passes a
    path explicitly.
    """

    if path is None and "pytest" in sys.modules:
        return

    env_path = path or Path(__file__).resolve().parents[1] / ".env"
    if not env_path.is_file():
        return

    for raw_line in env_path.read_text().splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if key not in ENV_KEYS:
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        os.environ.setdefault(key, value)
