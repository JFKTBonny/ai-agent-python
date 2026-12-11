"""Turn plain Python functions into LLM tools.

The model never runs your code. It only sees a *schema* (name, description,
JSON Schema of the arguments) and replies with a request like
`{"name": "add", "arguments": {"a": 2, "b": 3}}`. We then:

1. validate the arguments (models make mistakes!),
2. run the function,
3. send the result back as text.

The `@tool` decorator builds the schema automatically from type hints and the
docstring, using pydantic. Use `Annotated[type, Field(description=...)]` to
describe individual parameters.
"""

from __future__ import annotations

import inspect
import json
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any, get_type_hints

from pydantic import BaseModel, ValidationError, create_model

from .types import ToolCall, ToolResult


@dataclass
class Tool:
    name: str
    description: str
    fn: Callable[..., Any]
    args_model: type[BaseModel]
    requires_approval: bool = False

    def schema(self) -> dict[str, Any]:
        """JSON shape the LLM provider expects (Anthropic format)."""
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": self.args_model.model_json_schema(),
        }

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        # A decorated function is still callable as a normal function.
        return self.fn(*args, **kwargs)


def tool(
    fn: Callable[..., Any] | None = None,
    *,
    name: str | None = None,
    description: str | None = None,
    requires_approval: bool = False,
):
    """Decorator: `@tool` or `@tool(name=..., requires_approval=True)`."""

    def wrap(f: Callable[..., Any]) -> Tool:
        hints = get_type_hints(f, include_extras=True)
        fields: dict[str, Any] = {}
        for p in inspect.signature(f).parameters.values():
            annotation = hints.get(p.name, Any)
            default = ... if p.default is inspect.Parameter.empty else p.default
            fields[p.name] = (annotation, default)
        model = create_model(f"{f.__name__}_args", **fields)
        doc = description or inspect.getdoc(f) or ""
        if not doc:
            raise ValueError(f"Tool '{f.__name__}' needs a docstring: the model reads it!")
        return Tool(
            name=name or f.__name__,
            description=doc,
            fn=f,
            args_model=model,
            requires_approval=requires_approval,
        )

    return wrap(fn) if fn is not None else wrap


def format_validation_error(exc: ValidationError) -> str:
    """One short line per problem: the model fixes its call more reliably
    from readable sentences than from raw error dicts."""
    lines = []
    for e in exc.errors(include_url=False):
        field = ".".join(map(str, e["loc"])) or "arguments"
        got = f" (got {e['input']!r})" if e["type"] != "missing" else ""
        lines.append(f"- {field}: {e['msg']}{got}")
    return "Invalid arguments, fix them and call the tool again:\n" + "\n".join(lines)


def _to_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, BaseModel):
        return value.model_dump_json()
    try:
        return json.dumps(value, ensure_ascii=False, default=str)
    except TypeError:
        return str(value)


class ToolRegistry:
    """Holds tools by name and executes ToolCalls safely."""

    def __init__(self, tools: Iterable[Tool] = ()) -> None:
        self._tools: dict[str, Tool] = {}
        for t in tools:
            self.register(t)

    def register(self, t: Tool) -> None:
        if t.name in self._tools:
            raise ValueError(f"Duplicate tool name: {t.name}")
        self._tools[t.name] = t

    def __contains__(self, name: str) -> bool:
        return name in self._tools

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    @property
    def tools(self) -> list[Tool]:
        return list(self._tools.values())

    def execute(self, call: ToolCall) -> ToolResult:
        """Never raises: errors become `is_error=True` results the model can read
        and recover from (e.g. by retrying with corrected arguments)."""
        t = self._tools.get(call.name)
        if t is None:
            return ToolResult(call.id, f"Unknown tool '{call.name}'. Available: {list(self._tools)}", True)
        try:
            args = t.args_model.model_validate(call.arguments)
        except ValidationError as exc:
            return ToolResult(call.id, format_validation_error(exc), True)
        try:
            # Pass validated field values as-is (not model_dump(), which would turn
            # nested pydantic models into plain dicts).
            value = t.fn(**{name: getattr(args, name) for name in type(args).model_fields})
        except Exception as exc:  # tool bugs must not crash the agent
            return ToolResult(call.id, f"{type(exc).__name__}: {exc}", True)
        return ToolResult(call.id, _to_text(value))
