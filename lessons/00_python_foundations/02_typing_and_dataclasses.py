"""
Lesson 00.02 - Type hints & dataclasses: model your domain before you prompt
============================================================================

GOAL
    Replace "bags of dicts" with small typed objects.

WHY IT MATTERS FOR AI
    Agent code passes the same few concepts everywhere: messages, tool calls,
    tool results, usage. Typed objects give you autocomplete, catch typos
    before runtime (with mypy/pyright), and document intent. This is exactly
    how `agentkit/types.py` is written: open it after this lesson.

RUN
    python lessons/00_python_foundations/02_typing_and_dataclasses.py

KEY SKILLS
    - Type hints: list[str], dict[str, int], X | None, Literal, Protocol
    - @dataclass, frozen=True, field(default_factory=...)
    - Class methods as named constructors
    - Structural typing with Protocol (how agentkit swaps LLM providers)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Literal, Protocol

from agentkit.console import section, show, tip

Role = Literal["user", "assistant"]


@dataclass
class ChatMessage:
    role: Role
    content: str
    metadata: dict[str, str] = field(default_factory=dict)  # NOT `= {}`

    @classmethod
    def user(cls, content: str) -> ChatMessage:
        return cls(role="user", content=content)

    def to_api(self) -> dict[str, str]:
        return {"role": self.role, "content": self.content}


@dataclass(frozen=True)
class TokenUsage:
    """Immutable value object: safe to share, can be added together."""

    input_tokens: int
    output_tokens: int

    @property
    def total(self) -> int:
        return self.input_tokens + self.output_tokens

    def cost_usd(self, in_per_mtok: float, out_per_mtok: float) -> float:
        return (self.input_tokens * in_per_mtok + self.output_tokens * out_per_mtok) / 1_000_000

    def __add__(self, other: TokenUsage) -> TokenUsage:
        return TokenUsage(self.input_tokens + other.input_tokens,
                          self.output_tokens + other.output_tokens)


# Protocol = "anything with this method shape". No inheritance required.
class TextGenerator(Protocol):
    def generate(self, prompt: str) -> str: ...


class EchoModel:
    def generate(self, prompt: str) -> str:
        return f"echo: {prompt}"


class ShoutModel:
    def generate(self, prompt: str) -> str:
        return prompt.upper()


def run_pipeline(model: TextGenerator, prompt: str) -> str:
    return model.generate(prompt)


def main() -> None:
    section("1. Dataclass instead of dict")
    m = ChatMessage.user("Ciao!")
    show("object", m)
    show("API format", m.to_api())
    show("asdict()", asdict(m))
    tip("Typo `m.contnet` fails loudly; typo `d['contnet']` fails at 3am in production.")

    section("2. Frozen value objects")
    total = TokenUsage(1200, 300) + TokenUsage(800, 150)
    show("summed usage", total)
    show("total tokens", total.total)
    # Prices are illustrative: always check the provider's current pricing page.
    show("cost at $3 in / $15 out per MTok", f"${total.cost_usd(3, 15):.5f}")
    try:
        total.input_tokens = 0  # type: ignore[misc]
    except Exception as exc:
        show("mutating a frozen dataclass", type(exc).__name__)

    section("3. Protocol: swap implementations freely")
    for model in (EchoModel(), ShoutModel()):
        show(type(model).__name__, run_pipeline(model, "hello agent"))
    tip("agentkit.LLM is a Protocol, which is why ScriptedLLM (tests) and "
        "AnthropicLLM (real) are interchangeable.")


if __name__ == "__main__":
    main()

# ---------------------------------------------------------------------------
# PITFALLS
#   - Type hints are NOT enforced at runtime. Use pydantic (next lesson) for
#     data coming from outside (users, APIs, LLMs).
#   - `from __future__ import annotations` lets you reference a class inside
#     its own body (e.g. -> ChatMessage).
#
# TOOLING TIP
#   pip install mypy && mypy agentkit   # static type checking in seconds
#
# EXERCISES
#   1. Add a `ToolCall` dataclass (id, name, arguments: dict) and a
#      `ChatMessage.tool_calls: list[ToolCall]` field.
#   2. Write a third TextGenerator (e.g. ReverseModel) and run it through
#      run_pipeline without changing run_pipeline.
#   3. Run mypy on this file after introducing a deliberate type error.
# ---------------------------------------------------------------------------
