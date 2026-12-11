"""
Lesson 03.05 - Multi-agent: an orchestrator with specialist sub-agents
======================================================================

GOAL
    Wrap agents as tools (Agent.as_tool) and let an orchestrator delegate:
    a "researcher" that searches documents and a "writer" that drafts text.

WHY IT MATTERS
    Specialists get short, focused prompts and only the tools they need,
    and each starts with a clean context. That helps on big tasks, but costs
    more tokens and adds failure points.

RUN
    python lessons/03_agents/05_multi_agent.py [--offline]

KEY SKILLS
    - Agent.as_tool(name, description)
    - Writing delegation instructions (sub-agents see ONLY the task string)
    - Judging when multi-agent is worth it
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Annotated

from pydantic import Field

from agentkit import Agent, LLMResponse, ToolCall, get_llm, tool
from agentkit.console import is_offline, section, show, tip
from agentkit.retrieval import BM25Index

logging.basicConfig(level=logging.INFO, format="   [%(name)s] %(message)s")

index = BM25Index()
index.add_directory(Path(__file__).resolve().parents[2] / "data")


@tool
def search_policies(query: Annotated[str, Field(description="Search keywords")]) -> str:
    """Search company policy documents. Returns passages with [source] ids."""
    return "\n".join(f"[{c.source}] {c.text}" for _, c in index.search(query, k=2)) or "No results."


SCRIPT = [
    # orchestrator -> researcher
    LLMResponse("", [ToolCall("o1", "researcher",
                              {"task": "Find the shipping time and cost for standard delivery in Italy."})],
                "tool_use"),
    # researcher (sub-agent) searches, then answers
    LLMResponse("", [ToolCall("r1", "search_policies", {"query": "standard shipping Italy"})], "tool_use"),
    LLMResponse("Standard shipping in Italy: 2-4 business days, free above 50 EUR, else 4.90 EUR "
                "[shipping.md]."),
    # orchestrator -> writer
    LLMResponse("", [ToolCall("o2", "writer", {"task": (
        "Write a 3-sentence friendly email to customer Luca who asked when his 35 EUR order "
        "arrives. Facts: standard shipping in Italy takes 2-4 business days; free above 50 EUR, "
        "otherwise 4.90 EUR.")})], "tool_use"),
    # writer (sub-agent, no tools)
    LLMResponse("Hi Luca, thanks for your order! Standard delivery in Italy takes 2-4 business "
                "days, so it will be with you soon. Since your order is under 50 EUR, a 4.90 EUR "
                "shipping fee applies. Best, Nordwind Support"),
    # orchestrator final
    LLMResponse("Draft reply for Luca:\n\nHi Luca, thanks for your order! Standard delivery in "
                "Italy takes 2-4 business days, so it will be with you soon. Since your order is "
                "under 50 EUR, a 4.90 EUR shipping fee applies. Best, Nordwind Support"),
]


def main() -> None:
    llm = get_llm(is_offline(), script=SCRIPT)

    researcher = Agent(llm, tools=[search_policies], max_steps=5, name="researcher",
                       system="You research company policies. Return facts with sources, no prose.")
    writer = Agent(llm, name="writer", system="You write warm, concise customer emails. Use only the facts given.")

    orchestrator = Agent(
        llm,
        name="orchestrator",
        tools=[
            researcher.as_tool("researcher", "Looks up facts in company policies. Give a precise question."),
            writer.as_tool("writer", "Drafts customer emails. Include ALL facts the email needs in the task."),
        ],
        system="You coordinate specialists. First get facts from the researcher, then have the "
               "writer draft the reply. Sub-agents cannot see this conversation.",
    )

    section("Run")
    result = orchestrator.run("Customer Luca (order total 35 EUR, Italy) asks when his order "
                              "arrives and whether he pays shipping. Draft the reply.")
    section("Result")
    show("orchestrator steps", result.steps)
    show("delegations", [c.name for c in result.tool_calls])
    print(result.output)
    tip("Start with ONE agent. Go multi-agent only when one prompt gets too long, "
        "tool sets conflict, or sub-tasks can run in parallel.")


if __name__ == "__main__":
    main()

# ---------------------------------------------------------------------------
# EXERCISES
#   1. Add a "reviewer" sub-agent that checks the email against the facts and
#      returns APPROVED or a list of problems.
#   2. Track total tokens across all agents. How much more does this cost than
#      a single agent with both tools?
# ---------------------------------------------------------------------------
