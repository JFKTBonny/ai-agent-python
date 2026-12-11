"""
Lesson 03.01 - Your first agent with agentkit.Agent
===================================================

GOAL
    Run the same loop from lesson 02.02, now packaged in `Agent`, and read
    the trace: steps, tool calls, token usage, stop reason.

WHY IT MATTERS
    An agent = model + tools + loop + stopping rule. The model decides WHICH
    tools to call and WHEN to stop; your code decides WHAT is allowed.

RUN
    python lessons/03_agents/01_first_agent.py [--offline]

KEY SKILLS
    - Constructing an Agent (llm, tools, system prompt, max_steps)
    - Reading AgentResult
    - Turning on step-by-step logging
"""

from __future__ import annotations

import logging
from typing import Annotated, Literal

from pydantic import Field

from agentkit import Agent, LLMResponse, ToolCall, Usage, get_llm, tool
from agentkit.console import is_offline, section, show, tip

logging.basicConfig(level=logging.INFO, format="   [%(name)s] %(message)s")

RATES_TO_EUR = {"EUR": 1.0, "USD": 0.92, "GBP": 1.17, "JPY": 0.0061}
WEATHER = {"lisbon": (19, "sunny"), "oslo": (-3, "snow"), "tokyo": (9, "cloudy")}


@tool
def convert_currency(
    amount: float,
    from_currency: Annotated[Literal["EUR", "USD", "GBP", "JPY"], Field()],
    to_currency: Annotated[Literal["EUR", "USD", "GBP", "JPY"], Field()],
) -> str:
    """Convert an amount between currencies using today's rate."""
    value = amount * RATES_TO_EUR[from_currency] / RATES_TO_EUR[to_currency]
    return f"{amount} {from_currency} = {value:.2f} {to_currency}"


@tool
def get_weather(city: Annotated[str, Field(description="City name, e.g. 'Lisbon'")]) -> str:
    """Current weather for a city: temperature in Celsius and conditions."""
    data = WEATHER.get(city.lower())
    return f"{city}: {data[0]} C, {data[1]}" if data else f"No weather data for {city}"


SYSTEM = """You are a travel assistant.
- Use tools for weather and currency; never guess numbers.
- Call independent tools in parallel when possible.
- Answer in at most 3 sentences."""

SCRIPT = [
    LLMResponse("Let me check both.", [
        ToolCall("1", "get_weather", {"city": "Lisbon"}),
        ToolCall("2", "convert_currency", {"amount": 150, "from_currency": "USD", "to_currency": "EUR"}),
    ], "tool_use", Usage(420, 90)),
    LLMResponse("Lisbon is sunny at 19 C, perfect for walking. Your 150 USD is about "
                "138 EUR.", usage=Usage(560, 30)),
]


def main() -> None:
    agent = Agent(get_llm(is_offline(), script=SCRIPT),
                  tools=[convert_currency, get_weather], system=SYSTEM, max_steps=6)

    section("Run")
    result = agent.run("I'm going to Lisbon tomorrow with 150 USD. Weather? How much in euros?")

    section("Result")
    show("answer", result.output)
    show("steps (LLM calls)", result.steps)
    show("tools called", [f"{c.name}({c.arguments})" for c in result.tool_calls])
    show("tokens", result.usage)
    show("stopped because", result.stopped_reason)
    tip("Parallel tool calls in one step = fewer round trips = faster and cheaper.")


if __name__ == "__main__":
    main()

# ---------------------------------------------------------------------------
# EXERCISES
#   1. Ask about Oslo AND Tokyo. How many steps does it take?
#   2. Set max_steps=1 and observe stopped_reason.
#   3. Remove "never guess numbers" from the prompt; does the model still use tools?
# ---------------------------------------------------------------------------
