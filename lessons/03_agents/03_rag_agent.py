"""
Lesson 03.03 - RAG agent: answer from your documents, with citations
====================================================================

GOAL
    Index the policy documents in data/, expose search as a tool, and make
    the agent answer ONLY from retrieved text, citing sources.

WHY IT MATTERS
    Models don't know your company's policies, and they will confidently
    invent them. RAG grounds answers in your data. "Agentic RAG" (search as a
    tool) lets the model search several times and refine queries.

RUN
    python lessons/03_agents/03_rag_agent.py [--offline]

KEY SKILLS
    - Chunk -> index -> search (agentkit/retrieval.py)
    - Formatting retrieved chunks with source ids
    - Grounding instructions + "I don't know" behaviour
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

from pydantic import Field

from agentkit import Agent, LLMResponse, ToolCall, get_llm, tool
from agentkit.console import is_offline, section, show, tip
from agentkit.retrieval import BM25Index

DATA = Path(__file__).resolve().parents[2] / "data"
index = BM25Index()


@tool
def search_knowledge_base(
    query: Annotated[str, Field(description="Keywords to search, e.g. 'refund engraved item'")],
) -> str:
    """Search company policy documents (returns, shipping, warranty).
    Returns the most relevant passages with source ids like [returns_policy.md#1]."""
    hits = index.search(query, k=3)
    if not hits:
        return "No relevant passages found. Try different keywords."
    return "\n\n".join(f"[{c.source}#{c.index}] {c.text}" for _, c in hits)


SYSTEM = """You are Nordwind Outdoor's support assistant.
Answer ONLY using passages returned by search_knowledge_base.
- Search before answering. Search again with other keywords if results are weak.
- Cite sources in square brackets, e.g. [shipping.md#0].
- If the documents don't contain the answer, say you don't know and offer a human agent."""

SCRIPT = [
    LLMResponse("", [ToolCall("s1", "search_knowledge_base",
                              {"query": "return personalised engraved item"})], "tool_use"),
    LLMResponse("Unfortunately engraved (personalised) items can't be returned unless they are "
                "defective [returns_policy.md#0]. If yours has a defect, you can file a warranty "
                "claim with photos and your order id [warranty.md#1]."),
]


def main() -> None:
    n = index.add_directory(DATA)
    section("1. Retrieval alone (no LLM)")
    show("chunks indexed", n)
    for query in ["return personalised engraved item", "how long does a refund take"]:
        print(f"\n   query: {query!r}")
        for score, c in index.search(query, k=3):
            show(f"{score:.2f} [{c.source}#{c.index}]", c.text[:90] + "...")
    tip("Debug retrieval separately from generation. If the right chunk isn't "
        "retrieved, no prompt will fix the answer.")
    tip("Look at query 2: shipping.md ranks first only because it contains the word "
        "'take'. That's the weakness of keyword search; embeddings match MEANING. "
        "Agentic RAG also helps: the model can search again with better keywords.")

    section("2. Agentic RAG")
    agent = Agent(get_llm(is_offline(), script=SCRIPT), tools=[search_knowledge_base],
                  system=SYSTEM)
    result = agent.run("Can I return a knife I had engraved with my name?")
    show("searches", [c.arguments["query"] for c in result.tool_calls])
    show("answer", result.output)


if __name__ == "__main__":
    main()

# ---------------------------------------------------------------------------
# GOING FURTHER
#   - Embeddings + vector DB (e.g. sentence-transformers + Chroma/pgvector/Qdrant)
#     for semantic matches ("parcel" ~ "shipment").
#   - Hybrid search: combine BM25 and embedding scores.
#   - Re-ranking: retrieve 20, re-rank to the best 3.
#
# EXERCISES
#   1. Ask something not covered (e.g. "Do you sell bikes?"). Does it say "I don't know"?
#   2. Add a 4th document to data/ and query it.
#   3. Write 5 questions + the expected source file; measure retrieval hit rate@3.
# ---------------------------------------------------------------------------
