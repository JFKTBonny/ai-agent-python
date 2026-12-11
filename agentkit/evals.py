"""A small evaluation harness for agents.

You cannot improve what you don't measure. Every prompt or tool change can
fix one case and silently break three others. An eval set is a list of
inputs with checkable expectations, run after every change.

Checks here are deterministic (tools used, substrings). For open-ended
answers, add an "LLM-as-judge" check: a second model grades the answer
against a rubric (see lesson 04.02 exercises).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

from .agent import Agent, AgentResult


@dataclass
class EvalCase:
    name: str
    input: str
    expected_tools: list[str] = field(default_factory=list)
    forbidden_tools: list[str] = field(default_factory=list)
    must_contain: list[str] = field(default_factory=list)
    must_not_contain: list[str] = field(default_factory=list)
    max_steps: int | None = None


@dataclass
class EvalResult:
    case: EvalCase
    passed: bool
    failures: list[str]
    steps: int
    tokens: int


def check(case: EvalCase, result: AgentResult) -> list[str]:
    failures: list[str] = []
    used = {c.name for c in result.tool_calls}
    text = result.output.lower()
    failures += [f"expected tool '{t}' not called" for t in case.expected_tools if t not in used]
    failures += [f"forbidden tool '{t}' was called" for t in case.forbidden_tools if t in used]
    failures += [f"answer missing '{s}'" for s in case.must_contain if s.lower() not in text]
    failures += [f"answer contains '{s}'" for s in case.must_not_contain if s.lower() in text]
    if case.max_steps is not None and result.steps > case.max_steps:
        failures.append(f"took {result.steps} steps (max {case.max_steps})")
    if result.stopped_reason != "completed":
        failures.append(f"stopped: {result.stopped_reason}")
    return failures


def run_evals(cases: list[EvalCase], make_agent: Callable[[EvalCase], Agent]) -> list[EvalResult]:
    """`make_agent` builds a fresh agent per case (no state leaks between cases)."""
    out = []
    for case in cases:
        try:
            result = make_agent(case).run(case.input)
            failures = check(case, result)
            steps, tokens = result.steps, result.usage.input_tokens + result.usage.output_tokens
        except Exception as exc:  # a crash is a failed case, not a crashed eval run
            failures, steps, tokens = [f"crashed: {type(exc).__name__}: {exc}"], 0, 0
        out.append(EvalResult(case, not failures, failures, steps, tokens))
    return out


def print_report(results: list[EvalResult]) -> float:
    print(f"\n{'case':<34}{'result':<8}{'steps':>6}{'tokens':>8}  notes")
    print("-" * 90)
    for r in results:
        notes = "; ".join(r.failures)
        print(f"{r.case.name:<34}{'PASS' if r.passed else 'FAIL':<8}{r.steps:>6}{r.tokens:>8}  {notes}")
    rate = sum(r.passed for r in results) / len(results) if results else 0.0
    print("-" * 90)
    print(f"pass rate: {rate:.0%} ({sum(r.passed for r in results)}/{len(results)})")
    return rate
