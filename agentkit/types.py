"""Provider-neutral data types shared by every part of agentkit.

Why this file exists
--------------------
Every LLM provider (Anthropic, OpenAI, local models...) has its own JSON shape
for messages and tool calls. If our agent code depended on one of those shapes
directly, switching providers would mean rewriting the agent. Instead we define
*our own* small, typed vocabulary here, and each provider adapter (see llm.py)
translates to and from it.

Rule of thumb used across the repo: agent logic speaks `agentkit.types`,
only adapters speak provider JSON.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

Role = Literal["user", "assistant"]


@dataclass(frozen=True)
class ToolCall:
    """The model asking us to run a tool."""

    id: str
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class ToolResult:
    """What we send back after running a tool."""

    tool_call_id: str
    content: str
    is_error: bool = False


@dataclass
class Message:
    """One turn in a conversation.

    - A *user* message carries `text` and/or `tool_results`.
    - An *assistant* message carries `text` and/or `tool_calls`.
    """

    role: Role
    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_results: list[ToolResult] = field(default_factory=list)

    @classmethod
    def user(cls, text: str) -> Message:
        return cls(role="user", text=text)

    @classmethod
    def assistant(cls, text: str) -> Message:
        return cls(role="assistant", text=text)


@dataclass(frozen=True)
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0

    def __add__(self, other: Usage) -> Usage:
        return Usage(
            self.input_tokens + other.input_tokens,
            self.output_tokens + other.output_tokens,
        )


StopReason = Literal["end_turn", "tool_use", "max_tokens", "other"]


@dataclass(frozen=True)
class LLMResponse:
    """A single model completion, normalised."""

    text: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    stop_reason: StopReason = "end_turn"
    usage: Usage = Usage()

    def to_message(self) -> Message:
        return Message(role="assistant", text=self.text, tool_calls=list(self.tool_calls))
