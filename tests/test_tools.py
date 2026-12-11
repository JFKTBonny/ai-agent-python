from typing import Annotated, Literal

import pytest
from pydantic import Field

from agentkit import ToolCall, ToolRegistry, tool


@tool
def add(a: int, b: Annotated[int, Field(description="second number")] = 1) -> int:
    """Add two integers."""
    return a + b


@tool
def unit(u: Literal["c", "f"]) -> str:
    """Echo a unit."""
    return u


@tool
def boom() -> None:
    """Always fails."""
    raise RuntimeError("kaput")


def test_schema_has_types_descriptions_and_required():
    s = add.schema()
    assert s["name"] == "add"
    assert s["description"] == "Add two integers."
    props = s["input_schema"]["properties"]
    assert props["a"]["type"] == "integer"
    assert props["b"]["description"] == "second number"
    assert s["input_schema"]["required"] == ["a"]


def test_decorated_function_still_callable():
    assert add(2, 3) == 5


def test_execute_coerces_and_returns_text():
    r = ToolRegistry([add]).execute(ToolCall("1", "add", {"a": "2", "b": 3}))
    assert (r.content, r.is_error, r.tool_call_id) == ("5", False, "1")


@pytest.mark.parametrize(
    "call, fragment",
    [
        (ToolCall("1", "unit", {"u": "k"}), "Invalid arguments"),
        (ToolCall("2", "add", {}), "a: Field required"),
        (ToolCall("3", "nope", {}), "Unknown tool"),
        (ToolCall("4", "boom", {}), "RuntimeError: kaput"),
    ],
)
def test_errors_become_results_not_exceptions(call, fragment):
    r = ToolRegistry([add, unit, boom]).execute(call)
    assert r.is_error and fragment in r.content


def test_duplicate_names_rejected():
    with pytest.raises(ValueError):
        ToolRegistry([add, add])


def test_docstring_required():
    with pytest.raises(ValueError):
        @tool
        def undocumented(x: int) -> int:
            return x


def test_nested_model_argument_is_passed_as_model():
    from pydantic import BaseModel

    class Address(BaseModel):
        city: str

    @tool
    def ship(address: Address) -> str:
        """Ship to an address."""
        return f"{type(address).__name__}:{address.city}"

    r = ToolRegistry([ship]).execute(ToolCall("1", "ship", {"address": {"city": "Rome"}}))
    assert not r.is_error and r.content == "Address:Rome"
