"""
Lesson 00.05 - Iterators & generators: streaming and chunking
=============================================================

GOAL
    Produce and consume data lazily with `yield`.

WHY IT MATTERS FOR AI
    - Streaming responses ("typing" effect) are generators of text chunks.
    - Document processing for RAG = read -> chunk -> embed, one piece at a time,
      without loading 2 GB of PDFs into memory.
    - Batching requests to an embedding API is a generator pattern too.

RUN
    python lessons/00_python_foundations/05_iterators_and_generators.py

KEY SKILLS
    - yield / yield from, generator expressions
    - Chunking text with overlap (the core of RAG ingestion)
    - Batching with itertools.batched (Python 3.12+)
"""

from __future__ import annotations

import itertools
import time
from collections.abc import Iterable, Iterator

from agentkit.console import section, show, tip


def fake_stream(text: str, delay: float = 0.02) -> Iterator[str]:
    """Pretend to be a streaming LLM: yields a few characters at a time."""
    for i in range(0, len(text), 4):
        time.sleep(delay)
        yield text[i : i + 4]


def chunk_text(text: str, size: int = 60, overlap: int = 15) -> Iterator[str]:
    """Split text into overlapping windows of words.

    Overlap keeps sentences that cross a boundary retrievable from both chunks.
    """
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")
    words = text.split()
    step = size - overlap
    for start in range(0, max(len(words) - overlap, 1), step):
        yield " ".join(words[start : start + size])


def batched(items: Iterable[str], n: int) -> Iterator[tuple[str, ...]]:
    """Group items for batch APIs (embeddings accept many inputs per call)."""
    yield from itertools.batched(items, n)


def main() -> None:
    section("1. Consuming a stream")
    collected = []
    for piece in fake_stream("Agents are loops around a language model."):
        print(piece, end="", flush=True)  # flush=True -> appears immediately
        collected.append(piece)
    print()
    show("full text rebuilt", "".join(collected))
    tip("Always keep the full text while streaming: you need it for history/logs.")

    section("2. Chunking a document (RAG ingestion)")
    doc = " ".join(f"word{i}" for i in range(150))
    chunks = list(chunk_text(doc, size=60, overlap=15))
    show("number of chunks", len(chunks))
    for i, c in enumerate(chunks):
        w = c.split()
        show(f"chunk {i}", f"{w[0]} ... {w[-1]} ({len(w)} words)")
    tip("Typical production sizes: 200-800 tokens per chunk, 10-20% overlap. "
        "Chunk by structure (headings, paragraphs) when you can.")

    section("3. Lazy pipelines: nothing runs until you iterate")
    pipeline = (c.upper() for c in chunk_text(doc, 60, 15) if "word100" in c)
    show("pipeline object", pipeline)
    show("matching chunks", sum(1 for _ in pipeline))

    section("4. Batching for an embeddings API")
    for b in batched(chunks, 2):
        show("batch size", len(b))


if __name__ == "__main__":
    main()

# ---------------------------------------------------------------------------
# PITFALLS
#   - A generator can be consumed ONCE. list(gen) twice gives [] the 2nd time.
#   - Word counts != tokens. For exact counts use the provider's token
#     counting endpoint or tokenizer.
#
# EXERCISES
#   1. Write chunk_by_paragraph(text, max_words) that never splits a paragraph
#      unless it is longer than max_words.
#   2. Add a `source` and `index` to each chunk by yielding dicts instead of str.
#   3. Write `stream_to_file(chunks, path)` that writes while streaming.
# ---------------------------------------------------------------------------
