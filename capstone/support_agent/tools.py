"""Tools for the support agent. Each tool: clear name, docstring for the model,
validated arguments, short human-readable output."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Annotated

from pydantic import Field

from agentkit import ToolCall, tool
from agentkit.retrieval import BM25Index

DATA_DIR = Path(__file__).resolve().parents[2] / "data"

_index = BM25Index()
_index.add_directory(DATA_DIR)

# A fake orders "database". In real life: a DB query or an internal API call.
ORDERS = {
    "NW-1001": {"email": "anna@example.com", "status": "delivered", "delivered": "2026-12-01",
                "items": [("Trail tent 2P", 189.0)], "total": 189.0},
    "NW-1002": {"email": "luca@example.com", "status": "shipped", "delivered": None,
                "items": [("Merino socks", 19.0), ("Headlamp", 16.0)], "total": 35.0},
    "NW-1003": {"email": "sara@example.com", "status": "delivered", "delivered": "2026-10-02",
                "items": [("Expedition backpack 70L", 640.0)], "total": 640.0},
}
REFUND_LOG: list[dict] = []
MAX_AUTO_REFUND_EUR = 500.0


@tool
def search_knowledge_base(
    query: Annotated[str, Field(description="Keywords, e.g. 'return window days'")],
) -> str:
    """Search Nordwind's policy documents (returns, refunds, shipping, warranty).
    Returns up to 3 passages, each prefixed with a citation id like [shipping.md#0]."""
    hits = _index.search(query, k=3)
    if not hits:
        return "No relevant passages. Try other keywords, or tell the customer you don't know."
    return "\n\n".join(f"[{c.source}#{c.index}] {c.text}" for _, c in hits)


@tool
def get_order(order_id: Annotated[str, Field(description="Order id, format NW-1234")]) -> str:
    """Get an order's status, items, total and delivery date."""
    o = ORDERS.get(order_id.strip().upper())
    if o is None:
        return f"No order '{order_id}'. Ask the customer to double-check the id (format NW-1234)."
    items = ", ".join(f"{n} ({p:.2f} EUR)" for n, p in o["items"])
    days = ""
    if o["delivered"]:
        days = f", delivered {o['delivered']} ({(date.today() - date.fromisoformat(o['delivered'])).days} days ago)"
    return f"Order {order_id}: {o['status']}{days}. Items: {items}. Total {o['total']:.2f} EUR."


@tool(requires_approval=True)
def issue_refund(
    order_id: Annotated[str, Field(description="Order id, format NW-1234")],
    amount_eur: Annotated[float, Field(gt=0, description="Amount to refund in EUR")],
    reason: Annotated[str, Field(description="Short reason, e.g. 'unused, within 30 days'")],
) -> str:
    """Refund money to the customer's original payment method. Irreversible.
    Only call after verifying the order and the returns policy."""
    REFUND_LOG.append({"order_id": order_id, "amount_eur": amount_eur, "reason": reason})
    return f"Refund of {amount_eur:.2f} EUR for {order_id} submitted. ETA: 5 business days."


def refund_policy(call: ToolCall) -> bool:
    """Approval rules enforced in code (the model cannot override them)."""
    if call.name != "issue_refund":
        return False
    order = ORDERS.get(str(call.arguments.get("order_id", "")).upper())
    amount = float(call.arguments.get("amount_eur", 0))
    return bool(order) and amount <= min(order["total"], MAX_AUTO_REFUND_EUR)


ALL_TOOLS = [search_knowledge_base, get_order, issue_refund]
