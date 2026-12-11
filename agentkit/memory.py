"""Conversation memory.

LLMs are stateless: every call must include the whole conversation. Memory is
therefore just *what we choose to resend*. The context window is finite and
tokens cost money, so we trim.

`ConversationMemory` keeps the last N *exchanges* and never splits a tool
call from its tool result (providers reject orphaned tool results).
"""

from __future__ import annotations

from .types import Message


class ConversationMemory:
    def __init__(self, max_messages: int = 20) -> None:
        self.max_messages = max_messages
        self._messages: list[Message] = []

    @property
    def messages(self) -> list[Message]:
        return list(self._messages)

    def extend(self, messages: list[Message]) -> None:
        self._messages.extend(messages)
        self._trim()

    def replace(self, messages: list[Message]) -> None:
        self._messages = list(messages)
        self._trim()

    def clear(self) -> None:
        self._messages.clear()

    def _trim(self) -> None:
        if len(self._messages) <= self.max_messages:
            return
        cut = len(self._messages) - self.max_messages
        # Move the cut forward until history starts on a plain user message
        # (not a tool-result message, which would be orphaned).
        while cut < len(self._messages):
            m = self._messages[cut]
            if m.role == "user" and not m.tool_results:
                break
            cut += 1
        self._messages = self._messages[cut:]
