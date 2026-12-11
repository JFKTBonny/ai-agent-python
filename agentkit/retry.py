"""Retry with exponential backoff + jitter.

LLM APIs fail transiently (rate limits, overloaded servers, network blips).
Every production agent needs this. It is also a good example of a
*decorator factory*: a function that returns a decorator.
"""

from __future__ import annotations

import functools
import logging
import random
import time
from collections.abc import Callable
from typing import ParamSpec, TypeVar

P = ParamSpec("P")
R = TypeVar("R")

log = logging.getLogger("agentkit.retry")


def retry(
    attempts: int = 3,
    base_delay: float = 0.5,
    max_delay: float = 20.0,
    retry_on: tuple[type[BaseException], ...] = (Exception,),
) -> Callable[[Callable[P, R]], Callable[P, R]]:
    def decorator(fn: Callable[P, R]) -> Callable[P, R]:
        @functools.wraps(fn)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            for attempt in range(1, attempts + 1):
                try:
                    return fn(*args, **kwargs)
                except retry_on as exc:
                    if attempt == attempts:
                        raise
                    delay = min(max_delay, base_delay * 2 ** (attempt - 1))
                    delay *= random.uniform(0.5, 1.5)  # jitter avoids thundering herds
                    log.warning("%s failed (%s). Retry %d/%d in %.1fs",
                                fn.__name__, exc, attempt, attempts - 1, delay)
                    time.sleep(delay)
            raise AssertionError("unreachable")

        return wrapper

    return decorator
