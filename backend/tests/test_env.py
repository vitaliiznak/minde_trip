import os
from pathlib import Path

import pytest

from app.env import ENV_KEYS, load_local_env


def test_env_example_documents_only_used_keys() -> None:
    example = Path(__file__).resolve().parents[1] / ".env.example"
    documented: list[str] = []
    for line in example.read_text().splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        documented.append(stripped.split("=", 1)[0].strip())

    assert documented == list(ENV_KEYS)


def test_load_local_env_uses_quoted_values(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "\n".join(
            [
                "OPENAI_API_KEY=sk-example",
                "OPENAI_MODEL=gpt-5.6-luna",
                'LANGFUSE_PUBLIC_KEY="pk-lf-example"',
                "LANGFUSE_SECRET_KEY='sk-lf-example'",
                "LANGFUSE_BASE_URL=https://cloud.langfuse.com",
                "LANGFUSE_TRACING_ENVIRONMENT=local",
                "UNUSED_KEY=ignored",
            ]
        )
        + "\n"
    )
    for key in (*ENV_KEYS, "UNUSED_KEY"):
        monkeypatch.delenv(key, raising=False)

    load_local_env(env_file)

    assert {key: os.environ[key] for key in ENV_KEYS} == {
        "OPENAI_API_KEY": "sk-example",
        "OPENAI_MODEL": "gpt-5.6-luna",
        "LANGFUSE_PUBLIC_KEY": "pk-lf-example",
        "LANGFUSE_SECRET_KEY": "sk-lf-example",
        "LANGFUSE_BASE_URL": "https://cloud.langfuse.com",
        "LANGFUSE_TRACING_ENVIRONMENT": "local",
    }
    assert "UNUSED_KEY" not in os.environ


def test_load_local_env_does_not_override_existing_values(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("OPENAI_API_KEY=from-file\n")
    monkeypatch.setenv("OPENAI_API_KEY", "from-process")

    load_local_env(env_file)

    assert os.environ["OPENAI_API_KEY"] == "from-process"
