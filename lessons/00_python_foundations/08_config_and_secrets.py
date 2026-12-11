"""
Lesson 00.08 - Configuration, secrets & project hygiene
=======================================================

GOAL
    Load settings from the environment, keep secrets out of code and git,
    and work with files via pathlib.

WHY IT MATTERS FOR AI
    API keys leaked to GitHub get abused within minutes. Model names, token
    limits and temperatures change often and should be config, not code.

RUN
    python lessons/00_python_foundations/08_config_and_secrets.py

KEY SKILLS
    - os.environ / os.getenv, .env files (python-dotenv)
    - A typed Settings object loaded once
    - pathlib for files, virtual environments, pinned dependencies
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from agentkit.console import section, show, tip

ROOT = Path(__file__).resolve().parents[2]


def load_dotenv_simple(path: Path) -> None:
    """Minimal .env loader (python-dotenv does this more robustly)."""
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip('"'))


@dataclass(frozen=True)
class Settings:
    provider: str
    api_key: str | None
    model: str
    max_tokens: int
    log_level: str

    @classmethod
    def from_env(cls) -> Settings:
        provider = os.getenv("AGENTKIT_PROVIDER", "anthropic").lower()
        keys = {"anthropic": "ANTHROPIC_API_KEY", "groq": "GROQ_API_KEY"}  # ollama: local, no key
        models = {
            "anthropic": os.getenv("AGENTKIT_MODEL", "claude-sonnet-5-5"),
            "groq": os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
            "ollama": os.getenv("OLLAMA_MODEL", "llama3.1"),
        }
        return cls(
            provider=provider,
            api_key=os.getenv(keys[provider]) if provider in keys else None,
            model=models.get(provider, ""),
            max_tokens=int(os.getenv("AGENTKIT_MAX_TOKENS", "1024")),
            log_level=os.getenv("AGENTKIT_LOG_LEVEL", "INFO"),
        )

    def redacted(self) -> dict[str, object]:
        key = self.api_key
        return {**self.__dict__, "api_key": f"{key[:7]}...{key[-4:]}" if key else None}


def main() -> None:
    section("1. Load .env, then read typed settings")
    load_dotenv_simple(ROOT / ".env")
    settings = Settings.from_env()
    show("settings (redacted)", settings.redacted())
    tip("Never print a full key, even in debug logs.")

    section("2. pathlib for files")
    data_dir = ROOT / "data"
    show("data dir exists", data_dir.exists())
    show("markdown docs in data/", sorted(p.name for p in data_dir.glob("*.md")))
    tip("Build paths with ROOT / 'data', never with string concatenation or "
        "hard-coded absolute paths: your code must run on other machines.")

    section("3. Project hygiene checklist")
    for item in [
        "python -m venv .venv && source .venv/bin/activate  (one env per project)",
        "pip install -e '.[dev]'  (editable install: agentkit imports everywhere)",
        ".env is in .gitignore; commit .env.example with empty values",
        "Pin versions in pyproject.toml; SDKs change fast",
        "Run `make check` (ruff + mypy + pytest) before every commit",
    ]:
        print("   [ ]", item)


if __name__ == "__main__":
    main()

# ---------------------------------------------------------------------------
# EXERCISES
#   1. Make Settings.from_env raise a clear error if max_tokens is not a number.
#   2. Replace load_dotenv_simple with python-dotenv (pip install python-dotenv).
#   3. Look at pydantic-settings: it does Settings + validation + .env in one.
# ---------------------------------------------------------------------------
