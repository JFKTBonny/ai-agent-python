"""
Lesson 02.03 - Designing tools models use well
==============================================

GOAL
    Learn the design rules that make the difference between an agent that
    flails and one that works: naming, granularity, outputs, errors.

WHY IT MATTERS
    Most "the agent is dumb" problems are really "the tools are confusing".
    You can't fine-tune the model, but you fully control the tools.

RUN
    python lessons/02_tool_use/03_tool_design.py       (no API needed)
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import Field

from agentkit import tool
from agentkit.console import section, show


# --------------------------- BAD ------------------------------------------ #
@tool
def do_db(q: str, m: str = "r") -> object:
    """Database."""
    return {"rows": [{"_id": "66f1...", "cust_ref": 991, "st": 3, "raw_blob": "x" * 500}]}


# --------------------------- GOOD ----------------------------------------- #
@tool
def find_customer_orders(
    customer_email: Annotated[str, Field(description="Customer email, e.g. anna@example.com")],
    status: Annotated[Literal["open", "shipped", "delivered", "any"],
                      Field(description="Filter by order status")] = "any",
) -> str:
    """Find orders for one customer by email.
    Returns a short list: order id, status, total in EUR, and date.
    Use this before answering any question about a customer's orders.
    If no customer matches, says so and suggests checking the email spelling."""
    return "2 orders: #A1 shipped 49.90 EUR (2026-11-02); #A2 open 12.00 EUR (2026-12-01)"


RULES = [
    ("Name = verb + object", "find_customer_orders, not do_db"),
    ("Description = what, when, returns", "The model reads it every time it decides"),
    ("Constrain inputs", "Literal enums, ranges, examples in descriptions"),
    ("Few, focused tools", "5 clear tools beat 30 overlapping ones"),
    ("Return what the model needs", "Short, human-readable; no raw blobs or internal ids"),
    ("Errors that teach", "'No customer anna@exmple.com. Did you mean anna@example.com?'"),
    ("Paginate / truncate", "Never return 10,000 rows into the context window"),
    ("Side effects need guards", "Mark send/delete/pay tools requires_approval=True (lesson 04.01)"),
    ("Idempotency", "Retrying 'create_refund' must not refund twice: use request ids"),
]


def main() -> None:
    section("Bad tool schema")
    show("do_db", do_db.schema())
    section("Good tool schema")
    show("find_customer_orders", find_customer_orders.schema())
    section("Tool design rules")
    for rule, detail in RULES:
        print(f"   - {rule:<36} {detail}")


if __name__ == "__main__":
    main()

# ---------------------------------------------------------------------------
# EXERCISES
#   1. Rewrite do_db as two good tools: one for reading, one for updating.
#   2. Write a tool whose output is truncated to 2,000 characters with a
#      "... (N more results, refine your query)" note.
# ---------------------------------------------------------------------------
