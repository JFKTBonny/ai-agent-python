"""Adapter for OpenAI-compatible chat APIs: Groq (cloud) and Ollama (local).

Many providers speak the same "chat completions" JSON shape, so one adapter
covers them all; only the base URL, key and model change. Compare this file
with `AnthropicLLM` in llm.py: same agentkit types in and out, different JSON
on the wire. That is the whole point of the adapter pattern.

Uses only the standard library (urllib), so no extra install is needed.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
import uuid
from collections.abc import Iterator, Sequence
from typing import TYPE_CHECKING, Any

from .retry import retry
from .types import LLMResponse, Message, StopReason, ToolCall, Usage

if TYPE_CHECKING:
    from .tools import Tool

_STOP: dict[str, StopReason] = {"stop": "end_turn", "tool_calls": "tool_use", "length": "max_tokens"}


class TransientHTTPError(RuntimeError):
    """Rate limit, server error or network failure: worth retrying."""


class OpenAICompatLLM:
    def __init__(self, base_url: str, model: str, api_key: str | None = None,
                 provider: str = "openai-compatible", timeout: float = 120.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.provider = provider
        self.timeout = timeout

    # ---- translation helpers ------------------------------------------------
    @staticmethod
    def to_provider_messages(messages: Sequence[Message], system: str = "") -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = [{"role": "system", "content": system}] if system else []
        for m in messages:
            # Tool results are separate messages with role "tool" in this format.
            for r in m.tool_results:
                content = f"ERROR: {r.content}" if r.is_error else r.content
                out.append({"role": "tool", "tool_call_id": r.tool_call_id, "content": content})
            if m.role == "assistant":
                msg: dict[str, Any] = {"role": "assistant", "content": m.text or None}
                if m.tool_calls:
                    msg["tool_calls"] = [
                        {"id": c.id, "type": "function",
                         "function": {"name": c.name, "arguments": json.dumps(c.arguments)}}
                        for c in m.tool_calls
                    ]
                out.append(msg)
            elif m.text:
                out.append({"role": "user", "content": m.text})
        return out

    @staticmethod
    def tool_schema(t: Tool) -> dict[str, Any]:
        return {"type": "function", "function": {
            "name": t.name, "description": t.description, "parameters": t.args_model.model_json_schema()}}

    @staticmethod
    def _parse_arguments(raw: Any) -> dict[str, Any]:
        if isinstance(raw, dict):  # some servers (e.g. Ollama) may already send an object
            return raw
        try:
            parsed = json.loads(raw or "{}")
        except json.JSONDecodeError:
            return {}  # validation will report the missing fields back to the model
        return parsed if isinstance(parsed, dict) else {}

    @classmethod
    def from_provider_response(cls, data: dict[str, Any]) -> LLMResponse:
        choice = data["choices"][0]
        msg = choice.get("message", {})
        calls = [
            ToolCall(id=c.get("id") or f"call_{uuid.uuid4().hex[:12]}",
                     name=c["function"]["name"],
                     arguments=cls._parse_arguments(c["function"].get("arguments")))
            for c in msg.get("tool_calls") or []
        ]
        stop = _STOP.get(choice.get("finish_reason") or "", "other")
        if calls:
            stop = "tool_use"  # some local models report "stop" even when calling tools
        usage = data.get("usage") or {}
        return LLMResponse(
            text=msg.get("content") or "",
            tool_calls=calls,
            stop_reason=stop,
            usage=Usage(usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0)),
        )

    # ---- HTTP ------------------------------------------------------------------
    def _request(self, payload: dict[str, Any]) -> urllib.request.Request:
        headers = {"Content-Type": "application/json", "User-Agent": "agentkit/1.0"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return urllib.request.Request(f"{self.base_url}/chat/completions",
                                      data=json.dumps(payload).encode(), headers=headers)

    def _open(self, payload: dict[str, Any]):
        try:
            return urllib.request.urlopen(self._request(payload), timeout=self.timeout)
        except urllib.error.HTTPError as exc:
            body = exc.read().decode(errors="replace")[:500]
            if exc.code == 429 or exc.code >= 500:
                raise TransientHTTPError(f"{self.provider} HTTP {exc.code}: {body}") from exc
            raise RuntimeError(f"{self.provider} HTTP {exc.code}: {body}") from exc
        except urllib.error.URLError as exc:  # connection refused, DNS, timeout
            raise TransientHTTPError(f"cannot reach {self.provider} at {self.base_url}: {exc.reason}") from exc

    @retry(attempts=3, base_delay=1.0, retry_on=(TransientHTTPError,))
    def post(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Send a raw chat-completions payload and return the raw JSON reply."""
        with self._open(payload) as resp:
            return json.loads(resp.read())

    def _payload(self, messages, system, tools, max_tokens) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model,
            "max_tokens": max_tokens,
            "messages": self.to_provider_messages(messages, system),
        }
        if tools:
            payload["tools"] = [self.tool_schema(t) for t in tools]
        return payload

    # ---- public API ---------------------------------------------------------
    def complete(self, messages, *, system="", tools=(), max_tokens=1024) -> LLMResponse:
        return self.from_provider_response(self.post(self._payload(messages, system, tools, max_tokens)))

    def stream_text(self, messages, *, system="", max_tokens=1024) -> Iterator[str]:
        """Yield text chunks from a server-sent-events stream (no tools)."""
        payload = {**self._payload(messages, system, (), max_tokens), "stream": True}
        with self._open(payload) as resp:
            for raw in resp:
                line = raw.decode().strip()
                if not line.startswith("data:"):
                    continue
                data = line[len("data:"):].strip()
                if data == "[DONE]":
                    break
                choices = json.loads(data).get("choices") or [{}]
                if text := (choices[0].get("delta") or {}).get("content"):
                    yield text


def GroqLLM(model: str | None = None, api_key: str | None = None) -> OpenAICompatLLM:
    """Groq cloud API. Needs GROQ_API_KEY. Pick a model that supports tool use."""
    key = api_key or os.getenv("GROQ_API_KEY")
    if not key:
        raise RuntimeError("GROQ_API_KEY is not set. Add it to .env, or run the lesson with --offline.")
    return OpenAICompatLLM(
        base_url=os.getenv("GROQ_BASE_URL", "https://api.groq.com/openai/v1"),
        model=model or os.getenv("GROQ_MODEL") or "llama-3.3-70b-versatile",
        api_key=key,
        provider="groq",
    )


def OllamaLLM(model: str | None = None) -> OpenAICompatLLM:
    """Local Ollama server (`ollama serve`). No key needed. Pull the model first:
    `ollama pull llama3.1`."""
    host = os.getenv("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
    if not host.startswith("http"):
        host = f"http://{host}"
    return OpenAICompatLLM(
        base_url=f"{host}/v1",
        model=model or os.getenv("OLLAMA_MODEL") or "llama3.1",
        provider="ollama",
        timeout=300.0,  # local models on CPU can be slow
    )
