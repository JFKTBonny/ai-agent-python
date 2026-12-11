"""Smoke test: every lesson and the capstone demo must run offline.

This keeps the course consistent: if you change agentkit and break a lesson,
CI tells you immediately.
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
LESSONS = sorted((ROOT / "lessons").glob("*/*.py"))


def _run(args: list[str]) -> subprocess.CompletedProcess:
    env = {**os.environ, "PYTHONPATH": str(ROOT)}
    for var in ("ANTHROPIC_API_KEY", "GROQ_API_KEY", "AGENTKIT_PROVIDER"):
        env.pop(var, None)  # force offline
    return subprocess.run([sys.executable, *args, "--offline"], cwd=ROOT, env=env,
                          capture_output=True, text=True, timeout=120)


@pytest.mark.parametrize("path", LESSONS, ids=lambda p: f"{p.parent.name}/{p.name}")
def test_lesson_runs_offline(path):
    proc = _run([str(path)])
    assert proc.returncode == 0, proc.stderr[-2000:]


def test_capstone_demo_runs():
    proc = _run(["-m", "capstone.support_agent.app", "--demo"])
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert "refunds executed" in proc.stdout
