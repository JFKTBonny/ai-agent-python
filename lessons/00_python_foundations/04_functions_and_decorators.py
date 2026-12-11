"""
Lesson 00.04 - Functions, closures & decorators: how tools get registered
=========================================================================

GOAL
    Understand functions as objects, *args/**kwargs, closures, decorators and
    introspection with `inspect`.

WHY IT MATTERS FOR AI
    Every agent framework (LangChain, LlamaIndex, the OpenAI/Anthropic SDK
    helpers, and our agentkit) turns your functions into tools with a
    decorator. Once you can write one yourself, there is no magic left.

RUN
    python lessons/00_python_foundations/04_functions_and_decorators.py

KEY SKILLS
    - Functions are values: store them in dicts, pass them around
    - **kwargs unpacking: calling a function with a dict from the model
    - Closures & decorators (with functools.wraps)
    - inspect.signature + type hints -> automatic schemas
"""

from __future__ import annotations

import functools
import inspect
import time
from collections.abc import Callable
from typing import Any, get_type_hints

from agentkit.console import section, show, tip

# ---------------------------------------------------------------------------
# A minimal tool registry built from scratch (agentkit/tools.py is the
# production version of this exact idea).
# ---------------------------------------------------------------------------
REGISTRY: dict[str, Callable[..., Any]] = {}


def register(fn: Callable[..., Any]) -> Callable[..., Any]:
    """Simplest possible decorator: record the function, return it unchanged."""
    REGISTRY[fn.__name__] = fn
    return fn


def timed(fn: Callable[..., Any]) -> Callable[..., Any]:
    """A wrapping decorator: measures how long each call takes."""

    @functools.wraps(fn)  # keeps __name__, __doc__, signature for introspection
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        t0 = time.perf_counter()
        try:
            return fn(*args, **kwargs)
        finally:
            print(f"   [timed] {fn.__name__} took {(time.perf_counter() - t0) * 1000:.2f} ms")

    return wrapper


@register
@timed
def get_exchange_rate(base: str, quote: str = "EUR") -> float:
    """Return the exchange rate between two currencies (fake data)."""
    rates = {("USD", "EUR"): 0.92, ("GBP", "EUR"): 1.17}
    return rates.get((base.upper(), quote.upper()), 1.0)


@register
def word_count(text: str) -> int:
    """Count words in a text."""
    return len(text.split())


def describe(fn: Callable[..., Any]) -> dict[str, Any]:
    """Build a tiny schema from a function, like an LLM tool definition."""
    hints = get_type_hints(fn)
    params = {}
    for name, p in inspect.signature(fn).parameters.items():
        params[name] = {
            "type": getattr(hints.get(name), "__name__", "any"),
            "required": p.default is inspect.Parameter.empty,
        }
    return {"name": fn.__name__, "description": inspect.getdoc(fn), "parameters": params}


def make_counter() -> Callable[[], int]:
    """Closure: inner function remembers `count` between calls."""
    count = 0

    def increment() -> int:
        nonlocal count
        count += 1
        return count

    return increment


def main() -> None:
    section("1. Functions are values")
    show("registered tools", list(REGISTRY))

    section("2. Calling a function with arguments chosen by a 'model'")
    model_request = {"name": "get_exchange_rate", "arguments": {"base": "usd"}}
    fn = REGISTRY[model_request["name"]]
    show("result", fn(**model_request["arguments"]))  # ** unpacks dict -> kwargs
    tip("fn(**args) is the heart of tool execution. Validate args first (lesson 00.03)!")

    section("3. Introspection -> schema")
    for f in REGISTRY.values():
        show(f.__name__, describe(f))
    tip("Without functools.wraps, the timed() wrapper would hide the real "
        "signature and the schema would be wrong. Try removing it.")

    section("4. Closures keep state")
    step = make_counter()
    show("calls", [step(), step(), step()])
    tip("A closure is a lightweight way to give a tool private state "
        "(e.g. a rate limiter or a call counter).")


if __name__ == "__main__":
    main()

# ---------------------------------------------------------------------------
# EXERCISES
#   1. Write a decorator `max_calls(n)` (a decorator FACTORY, like
#      agentkit.retry) that raises after n calls. Hint: 3 levels of functions.
#   2. Make describe() map Python types to JSON Schema types
#      (str->"string", int->"integer", float->"number", bool->"boolean").
#   3. Read agentkit/tools.py and find where it does what you did here.
# ---------------------------------------------------------------------------
