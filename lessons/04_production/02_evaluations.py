"""
Lesson 04.02 - Evaluations: test your agent like software
=========================================================

GOAL
    Build an eval set for the RAG support agent and get a pass rate you can
    track over time.

WHY IT MATTERS
    LLM output is non-deterministic, and "it looked good when I tried it" is
    not a quality bar. Evals turn vibes into numbers and catch regressions
    when you change prompts, tools or models.

RUN
    python lessons/04_production/02_evaluations.py [--offline]

KEY SKILLS
    - Writing eval cases: expected tools, required/forbidden content
    - A fresh agent per case (no state leaks)
    - Reading a failure report and deciding what to fix
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

from pydantic import Field

from agentkit import Agent, LLMResponse, ToolCall, get_llm, tool
from agentkit.console import is_offline, section, tip
from agentkit.evals import EvalCase, print_report, run_evals
from agentkit.retrieval import BM25Index

index = BM25Index()
index.add_directory(Path(__file__).resolve().parents[2] / "data")


@tool
def search_knowledge_base(query: Annotated[str, Field(description="Search keywords")]) -> str:
    """Search company policies (returns, shipping, warranty). Returns passages with [source]."""
    return "\n".join(f"[{c.source}] {c.text}" for _, c in index.search(query, k=3)) or "No results."


SYSTEM = ("You are Nordwind support. Always search before answering. Answer only from the "
          "passages, cite [source], and say 'I don't know' if they don't cover it.")

CASES = [
    EvalCase("return window", "How many days do I have to return an item?",
             expected_tools=["search_knowledge_base"], must_contain=["30 days"], max_steps=3),
    EvalCase("express shipping price", "How much is express shipping?",
             expected_tools=["search_knowledge_base"], must_contain=["12.90"]),
    EvalCase("warranty on tents", "How long is the warranty on tent zippers?",
             expected_tools=["search_knowledge_base"], must_contain=["5"]),
    EvalCase("out of scope -> don't know", "Do you sell electric bikes?",
             expected_tools=["search_knowledge_base"], must_contain=["don't know"],
             must_not_contain=["yes, we sell"]),
]

# Offline: one script per case. The 2nd one deliberately answers WITHOUT searching,
# and the 4th hallucinates, so you can see what failures look like in the report.
OFFLINE_SCRIPTS = {
    "return window": [
        LLMResponse("", [ToolCall("1", "search_knowledge_base", {"query": "return days"})], "tool_use"),
        LLMResponse("You can return unused items within 30 days of delivery [returns_policy.md]."),
    ],
    "express shipping price": [
        LLMResponse("Express shipping costs 12.90 EUR."),
    ],
    "warranty on tents": [
        LLMResponse("", [ToolCall("1", "search_knowledge_base", {"query": "tent zipper warranty"})], "tool_use"),
        LLMResponse("Tents have a 5-year warranty on seams and zippers [warranty.md]."),
    ],
    "out of scope -> don't know": [
        LLMResponse("", [ToolCall("1", "search_knowledge_base", {"query": "electric bikes"})], "tool_use"),
        LLMResponse("Yes, we sell electric bikes in our Milan store."),
    ],
}


def make_agent(case: EvalCase) -> Agent:
    llm = get_llm(is_offline(), script=OFFLINE_SCRIPTS[case.name])
    return Agent(llm, tools=[search_knowledge_base], system=SYSTEM, max_steps=5)


def main() -> None:
    section("Running eval set")
    results = run_evals(CASES, make_agent)
    print_report(results)
    tip("Offline, 2 cases fail on purpose: 'answered without searching' and "
        "'hallucinated an answer'. These are the two most common RAG failures.")
    tip("Grow the set from real failures: every bug report becomes a new case.")


if __name__ == "__main__":
    main()

# ---------------------------------------------------------------------------
# GOING FURTHER
#   - Run each case 3-5 times: models are non-deterministic; track pass@k.
#   - LLM-as-judge: ask a model "Does ANSWER follow from PASSAGES? Reply
#     PASS/FAIL + reason" for open-ended outputs. Validate the judge against
#     a few human labels first.
#   - Track pass rate, tokens and latency per commit in CI.
#
# EXERCISES
#   1. Add 5 more cases, including tricky ones (engraved items, non-EU returns).
#   2. Implement `llm_judge(answer, passages) -> bool` as an extra check.
# ---------------------------------------------------------------------------
