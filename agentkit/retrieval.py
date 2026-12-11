"""Minimal retrieval for RAG, in pure Python (no vector DB needed to learn).

RAG = Retrieval-Augmented Generation:
    1. INGEST:   split documents into chunks
    2. INDEX:    make chunks searchable
    3. RETRIEVE: find the chunks most relevant to a query
    4. GENERATE: give those chunks to the model as context

This module uses BM25, a strong classic keyword ranking function. In
production you'd typically add embeddings (semantic search) and often combine
both ("hybrid search"). The interface below (`add`, `search`) stays the same,
so you can swap the implementation later without touching agent code.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

_TOKEN = re.compile(r"[a-zA-Z0-9àèéìòù]+")
STOPWORDS = frozenset(
    "a an and are as at be by can do does for from has have how i if in is it its of on or "
    "our so that the their this to was we what when where which who will with you your".split()
)


def _normalise(token: str) -> str:
    """Very light stemming: 'refunds' -> 'refund', 'items' -> 'item'.
    Real systems use a proper stemmer/lemmatiser, or embeddings."""
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def tokenize(text: str) -> list[str]:
    tokens = (m.group().lower() for m in _TOKEN.finditer(text))
    return [_normalise(t) for t in tokens if t not in STOPWORDS]


@dataclass(frozen=True)
class Chunk:
    text: str
    source: str
    index: int


def chunk_text(text: str, source: str, size: int = 80, overlap: int = 20) -> Iterator[Chunk]:
    """Paragraph-aware chunking: pack whole paragraphs up to `size` words;
    split only paragraphs that are longer than `size` (with overlap)."""
    buf: list[str] = []
    i = 0
    for para in (p.strip() for p in text.split("\n\n") if p.strip()):
        words = para.split()
        if len(buf) + len(words) > size and buf:
            yield Chunk(" ".join(buf), source, i)
            i += 1
            buf = []
        if len(words) > size:
            step = size - overlap
            for s in range(0, len(words), step):
                yield Chunk(" ".join(words[s : s + size]), source, i)
                i += 1
        else:
            buf.extend(words)
    if buf:
        yield Chunk(" ".join(buf), source, i)


class BM25Index:
    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self.chunks: list[Chunk] = []
        self._tf: list[Counter[str]] = []
        self._len: list[int] = []  # tokens per chunk, cached so search() doesn't recount
        self._df: Counter[str] = Counter()

    def add(self, chunks: Iterable[Chunk]) -> None:
        for c in chunks:
            tf = Counter(tokenize(c.text))
            self.chunks.append(c)
            self._tf.append(tf)
            self._len.append(sum(tf.values()))
            self._df.update(tf.keys())

    def add_directory(self, path: str | Path, pattern: str = "*.md", size: int = 80) -> int:
        before = len(self.chunks)
        for f in sorted(Path(path).glob(pattern)):
            self.add(chunk_text(f.read_text(encoding="utf-8"), source=f.name, size=size))
        return len(self.chunks) - before

    def search(self, query: str, k: int = 3) -> list[tuple[float, Chunk]]:
        n = len(self.chunks)
        if n == 0:
            return []
        avg_len = sum(self._len) / n
        q = tokenize(query)
        # IDF depends only on the term, so compute it once per query term.
        idf = {t: math.log(1 + (n - self._df[t] + 0.5) / (self._df[t] + 0.5)) for t in set(q)}
        scored = []
        for tf, length, chunk in zip(self._tf, self._len, self.chunks, strict=True):
            score = 0.0
            for term in q:
                f = tf.get(term)
                if not f:
                    continue
                score += idf[term] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * length / avg_len))
            if score > 0:
                scored.append((score, chunk))
        scored.sort(key=lambda x: x[0], reverse=True)
        return scored[:k]
