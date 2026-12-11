"""Tiny printing helpers so every lesson's output looks the same."""

from __future__ import annotations

import json
from typing import Any


def section(title: str) -> None:
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


def show(label: str, value: Any) -> None:
    if isinstance(value, (dict, list, tuple)):
        compact = json.dumps(value, ensure_ascii=False, default=str)
        value = compact if len(compact) <= 90 else json.dumps(
            value, indent=2, ensure_ascii=False, default=str)
    print(f"-> {label}:\n{value}\n" if "\n" in str(value) else f"-> {label}: {value}")


def tip(text: str) -> None:
    print(f"   TIP: {text}")


def is_offline() -> bool:
    """True if the lesson was started with --offline or no provider is configured."""
    import sys

    from .llm import active_provider

    return "--offline" in sys.argv or active_provider() is None
