"""The agent loop.

An "agent" is just this loop:

    while not done and steps < max_steps:
        response = llm(messages, tools)
        if response asks for tools:
            run them, append results, continue
        else:
            done

Everything else (memory, planning, guardrails) is built around it.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from typing import Annotated

from pydantic import Field

from .llm import LLM
from .tools import Tool, ToolRegistry, tool
from .types import Message, ToolCall, ToolResult, Usage

log = logging.getLogger("agentkit.agent")

ApproveFn = Callable[[ToolCall], bool]


@dataclass
class AgentResult:
    output: str
    messages: list[Message]
    steps: int
    usage: Usage = Usage()
    stopped_reason: str = "completed"
    tool_calls: list[ToolCall] = field(default_factory=list)


class Agent:
    def __init__(
        self,
        llm: LLM,
        tools: Iterable[Tool] = (),
        system: str = "You are a helpful assistant.",
        max_steps: int = 10,
        approve: ApproveFn | None = None,
        max_tokens: int = 1024,
        name: str = "agent",
    ) -> None:
        self.name = name
        self.llm = llm
        self.registry = ToolRegistry(tools)
        self.system = system
        self.max_steps = max_steps
        self.approve = approve
        self.max_tokens = max_tokens

    def _run_tool(self, call: ToolCall) -> ToolResult:
        t = self.registry.get(call.name)
        if t and t.requires_approval:
            ok = self.approve(call) if self.approve else False
            if not ok:
                log.info("[%s] tool %s DENIED", self.name, call.name)
                return ToolResult(call.id, "The user denied this action. Do not retry it.", True)
        result = self.registry.execute(call)
        log.info("[%s] tool %s(%s) -> %s%s", self.name, call.name, call.arguments,
                 "ERROR " if result.is_error else "", result.content[:200])
        return result

    def as_tool(self, name: str, description: str) -> Tool:
        """Wrap this agent as a tool another agent can call (multi-agent pattern).

        The sub-agent starts with a fresh context each time: the caller must
        pass a complete, self-contained task description.
        """

        def run_subagent(
            task: Annotated[str, Field(description="A complete, self-contained task description")],
        ) -> str:
            return self.run(task).output

        return tool(run_subagent, name=name, description=description)

    def run(self, user_input: str, history: Sequence[Message] = ()) -> AgentResult:
        messages: list[Message] = [*history, Message.user(user_input)]
        usage = Usage()
        all_calls: list[ToolCall] = []

        for step in range(1, self.max_steps + 1):
            resp = self.llm.complete(
                messages, system=self.system, tools=self.registry.tools, max_tokens=self.max_tokens
            )
            usage += resp.usage
            messages.append(resp.to_message())
            log.info("[%s] step %d stop=%s text=%r", self.name, step, resp.stop_reason, resp.text[:120])

            if not resp.tool_calls:
                return AgentResult(resp.text, messages, step, usage, "completed", all_calls)

            all_calls.extend(resp.tool_calls)
            results = [self._run_tool(c) for c in resp.tool_calls]
            messages.append(Message(role="user", tool_results=results))

        return AgentResult(
            "Stopped: reached max_steps before finishing.",
            messages, self.max_steps, usage, "max_steps", all_calls,
        )
