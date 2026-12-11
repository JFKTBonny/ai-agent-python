"""LLM middleware: wrap any LLM to add tracing, cost tracking or budgets.

This is the *decorator/proxy pattern*: a wrapper has the same `complete`
method as the thing it wraps, so the Agent can't tell the difference.
Wrappers compose:

    llm = BudgetLLM(TracingLLM(AnthropicLLM()), max_total_tokens=50_000)
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .llm import LLM
from .types import LLMResponse, Usage

# Illustrative USD prices per million tokens. ALWAYS check the provider's
# current pricing page and override these in your own config.
DEFAULT_PRICES: dict[str, tuple[float, float]] = {"default": (3.0, 15.0)}


@dataclass
class Span:
    call: int
    latency_s: float
    input_tokens: int
    output_tokens: int
    stop_reason: str
    tool_calls: list[str]
    cost_usd: float


@dataclass
class TracingLLM:
    """Records one Span per LLM call and optionally appends it to a JSONL file."""

    inner: LLM
    trace_file: Path | None = None
    price_per_mtok: tuple[float, float] = DEFAULT_PRICES["default"]
    spans: list[Span] = field(default_factory=list)

    def complete(self, messages, *, system="", tools=(), max_tokens=1024) -> LLMResponse:
        t0 = time.perf_counter()
        resp = self.inner.complete(messages, system=system, tools=tools, max_tokens=max_tokens)
        p_in, p_out = self.price_per_mtok
        span = Span(
            call=len(self.spans) + 1,
            latency_s=round(time.perf_counter() - t0, 3),
            input_tokens=resp.usage.input_tokens,
            output_tokens=resp.usage.output_tokens,
            stop_reason=resp.stop_reason,
            tool_calls=[c.name for c in resp.tool_calls],
            cost_usd=(resp.usage.input_tokens * p_in + resp.usage.output_tokens * p_out) / 1e6,
        )
        self.spans.append(span)
        if self.trace_file:
            with self.trace_file.open("a", encoding="utf-8") as f:
                f.write(json.dumps(asdict(span)) + "\n")
        return resp

    @property
    def total_usage(self) -> Usage:
        return Usage(sum(s.input_tokens for s in self.spans), sum(s.output_tokens for s in self.spans))

    @property
    def total_cost_usd(self) -> float:
        return sum(s.cost_usd for s in self.spans)


class BudgetExceeded(RuntimeError):
    pass


@dataclass
class BudgetLLM:
    """Refuses further calls once a token budget is spent (protects your wallet
    from runaway loops)."""

    inner: LLM
    max_total_tokens: int
    used: int = 0

    def complete(self, messages, *, system="", tools=(), max_tokens=1024) -> LLMResponse:
        if self.used >= self.max_total_tokens:
            raise BudgetExceeded(f"Token budget of {self.max_total_tokens} exhausted")
        resp = self.inner.complete(messages, system=system, tools=tools, max_tokens=max_tokens)
        self.used += resp.usage.input_tokens + resp.usage.output_tokens
        return resp
