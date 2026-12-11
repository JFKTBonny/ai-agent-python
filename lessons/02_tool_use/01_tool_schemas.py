"""
Lesson 02.01 - Tools: from Python function to LLM-readable schema
=================================================================

GOAL
    Use agentkit's @tool decorator, inspect the generated schema, and execute
    tool calls safely (validation errors, unknown tools, crashing tools).

WHY IT MATTERS
    Tools are how an agent acts: search, query a DB, send an email. The model
    picks tools ONLY from their name, description and schema, so the schema
    is part of your prompt.

RUN
    python lessons/02_tool_use/01_tool_schemas.py       (no API needed)

KEY SKILLS
    - Annotated[type, Field(description=...)] for parameter docs
    - Reading the JSON Schema the model receives
    - ToolRegistry.execute: errors become messages, not crashes
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import Field

from agentkit import ToolCall, ToolRegistry, tool
from agentkit.console import section, show, tip


@tool
def convert_temperature(
    value: Annotated[float, Field(description="The temperature to convert")],
    to: Annotated[Literal["celsius", "fahrenheit"], Field(description="Target unit")],
) -> float:
    """Convert a temperature between Celsius and Fahrenheit.
    Use when the user mentions a temperature in a different unit than they want."""
    return round(value * 9 / 5 + 32, 1) if to == "fahrenheit" else round((value - 32) * 5 / 9, 1)


@tool
def search_orders(
    customer_email: Annotated[str, Field(description="Exact customer email")],
    status: Annotated[Literal["open", "shipped", "delivered", "any"], Field()] = "any",
    limit: Annotated[int, Field(ge=1, le=20, description="Max results")] = 5,
) -> list[dict]:
    """Find a customer's orders. Returns id, status and total for each order."""
    fake_db = [
        {"id": "A1", "email": "anna@example.com", "status": "shipped", "total": 49.9},
        {"id": "A2", "email": "anna@example.com", "status": "open", "total": 12.0},
    ]
    rows = [o for o in fake_db if o["email"] == customer_email
            and (status == "any" or o["status"] == status)]
    return [{k: o[k] for k in ("id", "status", "total")} for o in rows[:limit]]


@tool
def buggy_tool(x: int) -> int:
    """A tool with a bug, to show error handling."""
    return x // 0


def main() -> None:
    registry = ToolRegistry([convert_temperature, search_orders, buggy_tool])

    section("1. What the model sees")
    show("search_orders schema", search_orders.schema())
    tip("Descriptions should say WHAT the tool does, WHEN to use it, and what it RETURNS.")

    section("2. Decorated functions are still normal functions")
    show("convert_temperature(100, 'fahrenheit')", convert_temperature(100, "fahrenheit"))

    section("3. Executing model tool calls")
    calls = [
        ToolCall("t1", "search_orders", {"customer_email": "anna@example.com", "status": "open"}),
        ToolCall("t2", "convert_temperature", {"value": "37", "to": "fahrenheit"}),  # str -> float
        ToolCall("t3", "convert_temperature", {"value": 37, "to": "kelvin"}),        # invalid enum
        ToolCall("t4", "send_email", {"to": "x"}),                                   # unknown tool
        ToolCall("t5", "buggy_tool", {"x": 1}),                                      # crashes
    ]
    for c in calls:
        r = registry.execute(c)
        show(f"{c.name}{' [ERROR]' if r.is_error else ''}", r.content[:160])
    tip("Every failure became a readable ToolResult. The agent loop keeps going "
        "and the model can correct itself.")


if __name__ == "__main__":
    main()

# ---------------------------------------------------------------------------
# EXERCISES
#   1. Write a `get_weather(city, unit)` tool returning fake data. Print its schema.
#   2. Make search_orders return a helpful message when no orders are found
#      instead of an empty list. Why is that better for the model?
# ---------------------------------------------------------------------------
