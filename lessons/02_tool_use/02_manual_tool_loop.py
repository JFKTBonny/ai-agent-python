"""
Lesson 02.02 - The tool loop, written by hand
=============================================

GOAL
    Implement the request -> tool_use -> tool_result -> answer cycle yourself,
    step by step, before using agentkit.Agent (which is this loop, cleaned up).

WHY IT MATTERS
    This loop IS an agent. Once you've written it, every framework is just
    variations: parallel tools, memory, approvals, tracing.

RUN
    python lessons/02_tool_use/02_manual_tool_loop.py [--offline]

KEY SKILLS
    - Reading tool_calls from a response
    - Appending assistant message + tool results in the right order
    - Stopping conditions: no more tool calls, or a step limit
"""

from __future__ import annotations

from typing import Annotated

from pydantic import Field

from agentkit import LLMResponse, Message, ToolCall, ToolRegistry, get_llm, tool
from agentkit.console import is_offline, section, show, tip

PRICES = {"laptop": 1200.0, "mouse": 25.0, "monitor": 310.0}


@tool
def get_price(product: Annotated[str, Field(description="Product name, lowercase")]) -> str:
    """Look up the unit price in EUR of a product in the catalogue."""
    price = PRICES.get(product.lower())
    return f"{price} EUR" if price is not None else f"Unknown product. Known: {list(PRICES)}"


@tool
def calculate(expression: Annotated[str, Field(description="Arithmetic, e.g. '2*310+25'")]) -> str:
    """Evaluate an arithmetic expression. Use it for ANY math instead of mental math."""
    allowed = set("0123456789+-*/(). ")
    if not set(expression) <= allowed:
        raise ValueError("Only digits and + - * / ( ) are allowed")
    return str(eval(expression, {"__builtins__": {}}))  # safe-ish: characters whitelisted


SCRIPT = [  # what a real model would plausibly do, used in --offline mode
    LLMResponse("I'll look up both prices.", [
        ToolCall("c1", "get_price", {"product": "monitor"}),
        ToolCall("c2", "get_price", {"product": "mouse"}),
    ], "tool_use"),
    LLMResponse("", [ToolCall("c3", "calculate", {"expression": "2*310.0+25.0"})], "tool_use"),
    LLMResponse("Two monitors and one mouse cost 645 EUR in total."),
]


def main() -> None:
    llm = get_llm(is_offline(), script=SCRIPT)
    registry = ToolRegistry([get_price, calculate])
    system = "You are a shop assistant. Use tools for prices and math."
    messages = [Message.user("How much for two monitors and a mouse?")]

    for step in range(1, 6):  # ALWAYS bound the loop
        section(f"Step {step}: call the model")
        resp = llm.complete(messages, system=system, tools=registry.tools)
        show("stop_reason", resp.stop_reason)
        if resp.text:
            show("model says", resp.text)

        messages.append(resp.to_message())  # 1) keep the assistant turn (with its tool calls)

        if not resp.tool_calls:  # 2) no tools requested -> final answer
            section("Done")
            show("final answer", resp.text)
            show("messages in transcript", len(messages))
            break

        results = []
        for call in resp.tool_calls:  # 3) run every requested tool
            r = registry.execute(call)
            show(f"tool {call.name}({call.arguments})", r.content)
            results.append(r)
        messages.append(Message(role="user", tool_results=results))  # 4) send results back
    else:
        print("Step limit reached without a final answer.")

    tip("Tool results go back in a USER message. Every tool_call id must get "
        "exactly one tool_result, or the API rejects the request.")


if __name__ == "__main__":
    main()

# ---------------------------------------------------------------------------
# EXERCISES
#   1. Print the provider JSON of the final transcript with
#      AnthropicLLM.to_provider_messages(messages). Study its shape.
#   2. Replace eval with a proper parser (the `ast` module) for safety.
#   3. Compare this file with agentkit/agent.py line by line.
# ---------------------------------------------------------------------------
