"""
Lesson 03.02 - Short-term and long-term memory
==============================================

GOAL
    Give an agent two kinds of memory:
      - SHORT-TERM: the current conversation (ConversationMemory)
      - LONG-TERM: facts that survive restarts (a JSON file behind 2 tools)

WHY IT MATTERS
    Users expect assistants to remember preferences across sessions. Storing
    facts outside the context window and retrieving them only when needed
    scales far better than resending everything forever.

RUN
    python lessons/03_agents/02_memory.py [--offline]

KEY SKILLS
    - Passing history into Agent.run(history=...)
    - Memory as tools: the model decides what is worth remembering
    - Persisting to disk with pathlib + json
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Annotated

from pydantic import Field

from agentkit import Agent, ConversationMemory, LLMResponse, ToolCall, get_llm, tool
from agentkit.console import is_offline, section, show, tip

MEMORY_FILE = Path(tempfile.gettempdir()) / "agentkit_long_term_memory.json"


def _load() -> list[str]:
    return json.loads(MEMORY_FILE.read_text()) if MEMORY_FILE.exists() else []


@tool
def remember(fact: Annotated[str, Field(description="One durable fact about the user, "
                                                    "e.g. 'User is vegetarian'")]) -> str:
    """Save a long-term fact about the user (preferences, constraints, personal details
    they shared). Do not save temporary or trivial information."""
    facts = _load()
    if fact not in facts:
        facts.append(fact)
        MEMORY_FILE.write_text(json.dumps(facts, indent=2))
    return f"Saved. {len(facts)} facts stored."


@tool
def recall() -> str:
    """Return all saved long-term facts about the user. Call at the start of any
    request where personal preferences might matter."""
    facts = _load()
    return "\n".join(f"- {f}" for f in facts) if facts else "No saved facts."


SYSTEM = "You are a personal assistant. Use remember/recall for long-term facts. Be brief."

SCRIPT = [
    # Session 1, turn 1
    LLMResponse("", [ToolCall("a", "remember", {"fact": "User is vegetarian"}),
                     ToolCall("b", "remember", {"fact": "User lives in Bologna"})], "tool_use"),
    LLMResponse("Got it, noted that you're vegetarian and live in Bologna."),
    # Session 1, turn 2 (uses short-term history, no tools needed)
    LLMResponse("You told me you live in Bologna."),
    # Session 2 (new process, empty short-term memory)
    LLMResponse("", [ToolCall("c", "recall", {})], "tool_use"),
    LLMResponse("Try tortellini filled with ricotta and spinach, a vegetarian take on a "
                "Bologna classic."),
]


def main() -> None:
    MEMORY_FILE.unlink(missing_ok=True)  # start clean so the demo is reproducible
    llm = get_llm(is_offline(), script=SCRIPT)
    agent = Agent(llm, tools=[remember, recall], system=SYSTEM)

    section("Session 1 - short-term memory carries the conversation")
    short = ConversationMemory(max_messages=30)
    for text in ["Hi! I'm vegetarian and I live in Bologna.", "Where do I live again?"]:
        result = agent.run(text, history=short.messages)
        short.replace(result.messages)
        show(f"user: {text}", result.output)

    section("Session 2 - fresh conversation, long-term memory only")
    result = agent.run("Suggest a dinner idea for tonight.")
    show("answer", result.output)
    show("long-term store on disk", _load())
    tip("Long-term memory needs governance: let users view and delete what is stored, "
        "and never store secrets or sensitive data without consent.")


if __name__ == "__main__":
    main()

# ---------------------------------------------------------------------------
# EXERCISES
#   1. Add a `forget(fact)` tool.
#   2. When facts grow to hundreds, recall() returns too much. Change recall to
#      take a query and use agentkit.retrieval.BM25Index over the facts.
# ---------------------------------------------------------------------------
