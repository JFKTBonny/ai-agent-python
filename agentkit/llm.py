"""LLM clients behind one small interface.

Implementations:

- `AnthropicLLM`  -> talks to the real Claude API.
- `GroqLLM`, `OllamaLLM` -> OpenAI-compatible APIs (see openai_compat.py):
                     Groq in the cloud, Ollama running locally.
- `ScriptedLLM`   -> returns pre-written responses. Used for tests, offline
                     lessons and evaluations, so you can study agent logic
                     without spending tokens or needing a key.

Which real provider runs is decided in one place, `active_provider()`:
`--provider NAME` on the command line, else AGENTKIT_PROVIDER, else the first
API key found (ANTHROPIC_API_KEY, then GROQ_API_KEY). Ollama needs no key, so
choose it explicitly: `--provider ollama` or AGENTKIT_PROVIDER=ollama.

Anything that has a `complete(...)` method with the same signature is an LLM
as far as the rest of agentkit is concerned (structural typing via Protocol).
"""

from __future__ import annotations

import os
import sys
from collections.abc import Iterator, Sequence
from typing import TYPE_CHECKING, Any, Protocol

from .openai_compat import GroqLLM, OllamaLLM, OpenAICompatLLM
from .retry import retry
from .types import LLMResponse, Message, StopReason, ToolCall, Usage

if TYPE_CHECKING:  # avoid import cycle at runtime
    from .tools import Tool

DEFAULT_MODEL = os.getenv("AGENTKIT_MODEL", "claude-sonnet-5-5")


class LLM(Protocol):
    def complete(
        self,
        messages: Sequence[Message],
        *,
        system: str = "",
        tools: Sequence[Tool] = (),
        max_tokens: int = 1024,
    ) -> LLMResponse: ...


# --------------------------------------------------------------------------- #
# Anthropic adapter
# --------------------------------------------------------------------------- #
class AnthropicLLM:
    """Adapter: agentkit types  <->  Anthropic Messages API JSON."""

    def __init__(self, model: str = DEFAULT_MODEL, api_key: str | None = None) -> None:
        try:
            import anthropic
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError("Install the SDK first:  pip install anthropic") from exc

        key = api_key or os.getenv("ANTHROPIC_API_KEY")
        if not key:
            raise RuntimeError(
                "ANTHROPIC_API_KEY is not set. Copy .env.example to .env and fill it in, "
                "or run the lesson with --offline."
            )
        self._anthropic = anthropic
        # One retry layer, not two: the SDK's built-in retries are switched off
        # so our visible @retry (see retry.py) is the only one. It retries only
        # transient failures; auth/bad-request errors fail fast, since retrying
        # them can never succeed.
        self.client = anthropic.Anthropic(api_key=key, max_retries=0)
        self.model = model
        transient = (anthropic.APIConnectionError, anthropic.RateLimitError, anthropic.InternalServerError)
        self._create = retry(attempts=3, base_delay=1.0, retry_on=transient)(self.client.messages.create)

    # ---- translation helpers ------------------------------------------------
    @staticmethod
    def to_provider_messages(messages: Sequence[Message]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for m in messages:
            blocks: list[dict[str, Any]] = []
            for r in m.tool_results:
                blocks.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": r.tool_call_id,
                        "content": r.content,
                        "is_error": r.is_error,
                    }
                )
            if m.text:
                blocks.append({"type": "text", "text": m.text})
            for c in m.tool_calls:
                blocks.append({"type": "tool_use", "id": c.id, "name": c.name, "input": c.arguments})
            out.append({"role": m.role, "content": blocks})
        return out

    @staticmethod
    def from_provider_response(resp: Any) -> LLMResponse:
        texts: list[str] = []
        calls: list[ToolCall] = []
        for block in resp.content:
            if block.type == "text":
                texts.append(block.text)
            elif block.type == "tool_use":
                calls.append(ToolCall(id=block.id, name=block.name, arguments=dict(block.input)))
        stop: StopReason = resp.stop_reason if resp.stop_reason in ("end_turn", "tool_use", "max_tokens") else "other"
        usage = Usage(resp.usage.input_tokens, resp.usage.output_tokens)
        return LLMResponse(text="".join(texts), tool_calls=calls, stop_reason=stop, usage=usage)

    def _kwargs(self, messages, system, tools, max_tokens) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "max_tokens": max_tokens,
            "messages": self.to_provider_messages(messages),
        }
        if system:
            kwargs["system"] = system
        if tools:
            kwargs["tools"] = [t.schema() for t in tools]
        return kwargs

    # ---- public API ---------------------------------------------------------
    def complete(self, messages, *, system="", tools=(), max_tokens=1024) -> LLMResponse:
        resp = self._create(**self._kwargs(messages, system, tools, max_tokens))
        return self.from_provider_response(resp)

    def stream_text(self, messages, *, system="", max_tokens=1024) -> Iterator[str]:
        """Yield text chunks as they arrive (no tools, for simplicity)."""
        with self.client.messages.stream(**self._kwargs(messages, system, (), max_tokens)) as s:
            yield from s.text_stream


# --------------------------------------------------------------------------- #
# Scripted (fake) LLM
# --------------------------------------------------------------------------- #
class ScriptedLLM:
    """Returns the given responses in order. Records every call it receives.

    >>> llm = ScriptedLLM([LLMResponse(text="hi")])
    >>> llm.complete([Message.user("hello")]).text
    'hi'
    """

    def __init__(self, responses: Sequence[LLMResponse]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def complete(self, messages, *, system="", tools=(), max_tokens=1024) -> LLMResponse:
        self.calls.append({"messages": list(messages), "system": system, "tools": list(tools)})
        if not self._responses:
            raise RuntimeError("ScriptedLLM ran out of scripted responses")
        return self._responses.pop(0)


PROVIDERS = ("anthropic", "groq", "ollama")


def active_provider() -> str | None:
    """The real provider to use, or None (-> offline). See module docstring."""
    argv = sys.argv
    for i, arg in enumerate(argv):
        if arg.startswith("--provider="):
            name: str | None = arg.split("=", 1)[1]
            break
        if arg == "--provider" and i + 1 < len(argv):
            name = argv[i + 1]
            break
    else:
        name = os.getenv("AGENTKIT_PROVIDER") or None
    if name:
        name = name.strip().lower()
        if name not in PROVIDERS:
            raise ValueError(f"Unknown provider {name!r}. Choose one of: {', '.join(PROVIDERS)}")
        return name
    if os.getenv("ANTHROPIC_API_KEY"):
        return "anthropic"
    if os.getenv("GROQ_API_KEY"):
        return "groq"
    return None


def make_llm(provider: str) -> AnthropicLLM | OpenAICompatLLM:
    """Build the real client for a provider name."""
    if provider == "anthropic":
        return AnthropicLLM()
    if provider == "groq":
        return GroqLLM()
    if provider == "ollama":
        return OllamaLLM()
    raise ValueError(f"Unknown provider {provider!r}. Choose one of: {', '.join(PROVIDERS)}")


def get_llm(offline: bool = False, script: Sequence[LLMResponse] = ()) -> LLM:
    """One place that decides which LLM a lesson uses."""
    provider = None if offline else active_provider()
    if provider is None:
        if not offline:
            print("[agentkit] No provider configured (ANTHROPIC_API_KEY, GROQ_API_KEY or "
                  "--provider ollama) -> running with ScriptedLLM (offline).\n")
        return ScriptedLLM(script)
    return make_llm(provider)
