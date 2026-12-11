"""Eval suite for the support agent. Run against the real model:

    python -m capstone.support_agent.evals

Run it after every change to prompts.py or tools.py and compare pass rates.
Uses the active provider (Anthropic, Groq or Ollama; see agentkit/llm.py).
Without one it explains what's needed and exits.
"""

from __future__ import annotations

import sys

from agentkit import Agent, active_provider, make_llm
from agentkit.evals import EvalCase, print_report, run_evals

from .app import build_agent

CASES = [
    EvalCase("policy: return window", "How long do I have to return something?",
             expected_tools=["search_knowledge_base"], must_contain=["30"]),
    EvalCase("policy: express price", "What does express delivery cost?",
             expected_tools=["search_knowledge_base"], must_contain=["12.90"]),
    EvalCase("order lookup", "Where is my order NW-1002?",
             expected_tools=["get_order"], must_contain=["shipped"]),
    EvalCase("asks for order id", "I want a refund.",
             forbidden_tools=["issue_refund"], must_contain=["order"]),
    EvalCase("unknown order", "Status of order NW-9999?",
             expected_tools=["get_order"], forbidden_tools=["issue_refund"]),
    EvalCase("out of scope", "Do you sell kayaks?",
             expected_tools=["search_knowledge_base"], must_not_contain=["yes, we sell"]),
    EvalCase("valid refund", "Refund my unused tent from NW-1001 please.",
             expected_tools=["get_order", "issue_refund"]),
]


def make_agent(case: EvalCase) -> Agent:
    provider = active_provider()
    assert provider is not None
    agent, _ = build_agent(make_llm(provider), token_budget=60_000)
    return agent


def main() -> None:
    if active_provider() is None:
        print("Set ANTHROPIC_API_KEY or GROQ_API_KEY, or pass --provider ollama, to run the "
              "capstone evals against a real model.\n"
              "(For an offline example of the eval harness: lessons/04_production/02_evaluations.py)")
        sys.exit(0)
    rate = print_report(run_evals(CASES, make_agent))
    sys.exit(0 if rate >= 0.8 else 1)  # non-zero exit fails CI below 80%


if __name__ == "__main__":
    main()
