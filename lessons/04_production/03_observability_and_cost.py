"""
Lesson 04.03 - Observability & cost: see every call, know every cent
====================================================================

GOAL
    Wrap the LLM in TracingLLM to record latency, tokens, tool calls and cost
    for every call, write them as JSONL, and summarise a run.

WHY IT MATTERS
    In production you'll be asked "why did the agent do that?" and "why did
    the bill triple?". Traces answer both. JSONL (one JSON object per line)
    is easy to grep, load in pandas, or ship to a tracing tool.

RUN
    python lessons/04_production/03_observability_and_cost.py [--offline]

KEY SKILLS
    - Middleware composition (wrapping an LLM transparently)
    - Structured JSONL traces
    - Cost per run and the main cost levers
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from agentkit import Agent, LLMResponse, ToolCall, Usage, get_llm, tool
from agentkit.console import is_offline, section, show, tip
from agentkit.middleware import TracingLLM


@tool
def lookup_stock(sku: str) -> str:
    """Return warehouse stock for a product SKU."""
    return {"TENT-2P": "14 units", "BAG-40L": "0 units, restock on 2026-12-20"}.get(sku, "unknown SKU")


SCRIPT = [
    LLMResponse("", [ToolCall("1", "lookup_stock", {"sku": "TENT-2P"}),
                     ToolCall("2", "lookup_stock", {"sku": "BAG-40L"})], "tool_use", Usage(510, 70)),
    LLMResponse("TENT-2P: 14 in stock. BAG-40L: out of stock until 20 December.", usage=Usage(640, 25)),
]


def main() -> None:
    trace_path = Path(tempfile.gettempdir()) / "agentkit_trace.jsonl"
    trace_path.unlink(missing_ok=True)
    traced = TracingLLM(get_llm(is_offline(), script=SCRIPT), trace_file=trace_path)
    agent = Agent(traced, tools=[lookup_stock], system="Inventory assistant. Be brief.")

    section("Run")
    show("answer", agent.run("Do we have TENT-2P and BAG-40L in stock?").output)

    section("Trace (one JSON line per LLM call)")
    for line in trace_path.read_text().splitlines():
        print("  ", line)

    section("Summary")
    spans = [json.loads(line) for line in trace_path.read_text().splitlines()]
    show("LLM calls", len(spans))
    show("total tokens", traced.total_usage)
    show("total latency (s)", round(sum(s["latency_s"] for s in spans), 3))
    show("estimated cost (USD, illustrative prices)", f"{traced.total_cost_usd:.5f}")

    section("Cost levers, biggest first")
    for lever in [
        "Pick the smallest model that passes your evals (route easy tasks to cheaper models).",
        "Shorten the system prompt and tool descriptions: they're resent EVERY call.",
        "Trim/summarise history; truncate big tool outputs.",
        "Use prompt caching for long, stable prefixes (system prompt, documents).",
        "Fewer steps: parallel tool calls, better tools, clearer instructions.",
        "Batch APIs for offline jobs are usually much cheaper than real-time calls.",
    ]:
        print("   -", lever)
    tip("Input tokens usually dominate agent costs: each step resends the whole transcript.")


if __name__ == "__main__":
    main()

# ---------------------------------------------------------------------------
# EXERCISES
#   1. Load the JSONL into pandas and plot latency per call.
#   2. Add the agent's name and the user's request id to each span.
#   3. Look at OpenTelemetry: the industry standard for traces. Map Span to an
#      OTel span with attributes.
# ---------------------------------------------------------------------------
