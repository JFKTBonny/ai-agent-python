"""
Lesson 03.04 - Plan-and-execute: think first, then act
======================================================

GOAL
    Split a task into a typed plan (structured output), execute each step
    with a tool-using agent, then synthesise a final answer.

WHY IT MATTERS
    The plain loop ("ReAct": reason + act, step by step) is great for short
    tasks. For longer tasks, an explicit plan is easier to inspect, log,
    show to a user for approval, and retry step by step.

RUN
    python lessons/03_agents/04_plan_and_execute.py [--offline]

KEY SKILLS
    - Planner -> Executor -> Synthesiser pipeline
    - Passing results between steps explicitly
    - When to use a plan vs. a plain loop
"""

from __future__ import annotations

import json
from typing import Annotated, Literal

from pydantic import BaseModel, Field

from agentkit import LLM, Agent, LLMResponse, Message, ToolCall, get_llm, tool
from agentkit.console import is_offline, section, show, tip

RATES_TO_EUR = {"EUR": 1.0, "USD": 0.92, "GBP": 1.17}


@tool
def convert_currency(amount: float,
                     from_currency: Annotated[Literal["EUR", "USD", "GBP"], Field()],
                     to_currency: Annotated[Literal["EUR", "USD", "GBP"], Field()]) -> str:
    """Convert an amount between currencies using today's rate."""
    return f"{amount * RATES_TO_EUR[from_currency] / RATES_TO_EUR[to_currency]:.2f} {to_currency}"


class Step(BaseModel):
    id: int
    instruction: str = Field(description="One concrete action, self-contained")


class Plan(BaseModel):
    goal: str
    steps: list[Step] = Field(min_length=1, max_length=6)


def make_plan(llm: LLM, task: str) -> Plan:
    system = ("Break the task into 1-6 small sequential steps. Reply with JSON matching "
              f"this schema, nothing else:\n{json.dumps(Plan.model_json_schema())}")
    raw = llm.complete([Message.user(task)], system=system, max_tokens=600).text
    return Plan.model_validate_json(raw[raw.find("{"): raw.rfind("}") + 1])


SCRIPT = [
    # planner
    LLMResponse(json.dumps({"goal": "Find the cheaper laptop in EUR", "steps": [
        {"id": 1, "instruction": "Convert 1200 USD to EUR"},
        {"id": 2, "instruction": "Convert 1000 GBP to EUR"},
        {"id": 3, "instruction": "Compare the two EUR prices and state the difference"},
    ]})),
    # executor step 1
    LLMResponse("", [ToolCall("a", "convert_currency",
                              {"amount": 1200, "from_currency": "USD", "to_currency": "EUR"})], "tool_use"),
    LLMResponse("1200 USD = 1104.00 EUR"),
    # executor step 2
    LLMResponse("", [ToolCall("b", "convert_currency",
                              {"amount": 1000, "from_currency": "GBP", "to_currency": "EUR"})], "tool_use"),
    LLMResponse("1000 GBP = 1170.00 EUR"),
    # executor step 3 (no tool needed)
    LLMResponse("The USD laptop (1104.00 EUR) is cheaper by 66.00 EUR."),
    # synthesiser
    LLMResponse("Buy the US laptop: 1104 EUR vs 1170 EUR for the UK one, saving 66 EUR."),
]


def main() -> None:
    llm = get_llm(is_offline(), script=SCRIPT)
    task = "Laptop A costs 1200 USD, laptop B costs 1000 GBP. Which is cheaper in euros?"

    section("1. Plan")
    plan = make_plan(llm, task)
    for s in plan.steps:
        show(f"step {s.id}", s.instruction)
    tip("This is the moment to show the plan to a human for approval on risky tasks.")

    section("2. Execute")
    executor = Agent(llm, tools=[convert_currency], max_steps=4,
                     system="Do exactly the one step you're given. Reply with the result only.")
    results: dict[int, str] = {}
    for s in plan.steps:
        context = "\n".join(f"Result of step {k}: {v}" for k, v in results.items())
        results[s.id] = executor.run(f"{context}\n\nStep: {s.instruction}".strip()).output
        show(f"step {s.id} result", results[s.id])

    section("3. Synthesise")
    summary = "\n".join(f"{k}. {v}" for k, v in results.items())
    final = llm.complete([Message.user(f"Task: {task}\nStep results:\n{summary}\n"
                                       "Give the final answer in one sentence.")]).text
    show("final", final)


if __name__ == "__main__":
    main()

# ---------------------------------------------------------------------------
# WHEN TO USE WHICH
#   Plain loop (03.01): short tasks, few tools, unclear path.
#   Plan-and-execute:   long tasks, need for audit/approval, steps retryable.
#   Re-planning:        after each step, let the planner revise the remaining steps.
#
# EXERCISES
#   1. Add re-planning: if a step result contains "error", ask the planner
#      for a new plan for the remaining work.
#   2. Steps 1 and 2 are independent: run them concurrently (lesson 00.06).
# ---------------------------------------------------------------------------
