"""
Lesson 00.07 - Errors, retries & logging: agents fail, plan for it
==================================================================

GOAL
    Handle failures deliberately and make agent behaviour observable.

WHY IT MATTERS FOR AI
    In an agent, three kinds of failure are NORMAL, not exceptional:
      1. Transient API errors (rate limits, timeouts)   -> retry with backoff
      2. Model mistakes (bad tool args, invalid JSON)   -> feed error back to model
      3. Your bugs inside tools                         -> catch, log, report
    And when an agent misbehaves, logs of each step are the only way to see why.

RUN
    python lessons/00_python_foundations/07_errors_retries_logging.py

KEY SKILLS
    - Custom exception hierarchy
    - try/except/else/finally, re-raising with `from`
    - Exponential backoff with jitter
    - The logging module (levels, format, per-module loggers)
"""

from __future__ import annotations

import logging

from agentkit.console import section, show, tip
from agentkit.retry import retry

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger("lesson.errors")


# A small hierarchy lets callers catch exactly what they can handle.
class AgentError(Exception):
    """Base class for everything our agent raises."""


class TransientError(AgentError):
    """Worth retrying (rate limit, timeout, 5xx)."""


class ToolInputError(AgentError):
    """The model sent bad arguments: tell the model, don't retry blindly."""


attempts_seen = {"n": 0}


@retry(attempts=4, base_delay=0.1, retry_on=(TransientError,))
def flaky_api_call() -> str:
    attempts_seen["n"] += 1
    if attempts_seen["n"] < 3:
        raise TransientError("429 Too Many Requests")
    return "success"


def divide_tool(a: float, b: float) -> float:
    if b == 0:
        raise ToolInputError("b must not be zero; choose a non-zero divisor")
    return a / b


def run_tool_safely(fn, **kwargs) -> dict:
    """The pattern every agent uses: never let a tool crash the loop."""
    try:
        value = fn(**kwargs)
    except ToolInputError as exc:
        log.warning("model sent bad input to %s: %s", fn.__name__, exc)
        return {"is_error": True, "content": f"Invalid input: {exc}"}
    except Exception:
        log.exception("bug inside tool %s", fn.__name__)  # logs the traceback
        return {"is_error": True, "content": "Internal tool error"}
    else:
        return {"is_error": False, "content": str(value)}


def main() -> None:
    section("1. Retry transient errors with backoff")
    show("result", flaky_api_call())
    show("attempts needed", attempts_seen["n"])
    tip("Only retry what is retryable. Retrying a 400 Bad Request wastes money.")

    section("2. Turn model mistakes into feedback")
    show("good call", run_tool_safely(divide_tool, a=10, b=4))
    show("bad call", run_tool_safely(divide_tool, a=10, b=0))
    tip("Error messages for the model should say HOW to fix the problem.")

    section("3. Wrapping low-level errors with context")
    try:
        try:
            {}["missing"]
        except KeyError as exc:
            raise AgentError("config key 'missing' not found") from exc
    except AgentError as exc:
        show("error", exc)
        show("caused by", repr(exc.__cause__))

    section("4. Logging levels")
    log.debug("hidden at INFO level: use for full prompts")
    log.info("normal progress: step 1, called tool X")
    log.warning("something odd but recoverable")
    tip("Set logging to DEBUG while developing an agent to see every step; "
        "agentkit logs under the 'agentkit' logger name.")


if __name__ == "__main__":
    main()

# ---------------------------------------------------------------------------
# PITFALLS
#   - Bare `except:` also catches KeyboardInterrupt. Use `except Exception`.
#   - Never log API keys or full user PII. Redact before logging.
#
# EXERCISES
#   1. Make run_tool_safely return how long the tool took (finally + time).
#   2. Configure logging to also write to a file `agent.log`.
#   3. Write a `CircuitBreaker` class: after 5 consecutive failures, refuse
#      calls for 30 seconds.
# ---------------------------------------------------------------------------
