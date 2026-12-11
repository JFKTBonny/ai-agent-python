"""
Lesson 00.06 - async/await: doing many LLM calls at once
========================================================

GOAL
    Understand coroutines, asyncio.gather, timeouts and concurrency limits.

WHY IT MATTERS FOR AI
    LLM calls are slow I/O (seconds each). Running 20 evaluations, summarising
    50 documents, or calling 3 tools in parallel sequentially is 20x slower
    than necessary. asyncio lets one thread wait on many requests at once.
    Every major SDK ships an async client (e.g. anthropic.AsyncAnthropic).

RUN
    python lessons/00_python_foundations/06_async_and_concurrency.py

KEY SKILLS
    - async def / await / asyncio.run
    - asyncio.gather for fan-out
    - asyncio.Semaphore to respect rate limits
    - asyncio.wait_for for timeouts
"""

from __future__ import annotations

import asyncio
import random
import time

from agentkit.console import section, show, tip


async def fake_llm_call(prompt: str) -> str:
    """Simulates a network call that takes 0.3-0.6 s."""
    await asyncio.sleep(random.uniform(0.3, 0.6))  # NOT time.sleep: that blocks everything
    return f"summary of {prompt!r}"


async def limited_call(sem: asyncio.Semaphore, prompt: str) -> str:
    async with sem:  # at most N calls inside this block at once
        return await fake_llm_call(prompt)


async def main_async() -> None:
    docs = [f"doc-{i}" for i in range(8)]

    section("1. Sequential (slow)")
    t0 = time.perf_counter()
    for d in docs:
        await fake_llm_call(d)
    show("seconds", round(time.perf_counter() - t0, 2))

    section("2. Concurrent with gather (fast)")
    t0 = time.perf_counter()
    results = await asyncio.gather(*(fake_llm_call(d) for d in docs))
    show("seconds", round(time.perf_counter() - t0, 2))
    show("first result", results[0])
    tip("gather keeps the ORDER of inputs, even though calls finish in any order.")

    section("3. Concurrency limit (rate limits!)")
    sem = asyncio.Semaphore(3)
    t0 = time.perf_counter()
    await asyncio.gather(*(limited_call(sem, d) for d in docs))
    show("seconds with max 3 in flight", round(time.perf_counter() - t0, 2))
    tip("Providers limit requests and tokens per minute. A Semaphore is the "
        "simplest way to stay under the limit.")

    section("4. Timeouts and partial failure")
    async def slow() -> str:
        await asyncio.sleep(2)
        return "too late"

    try:
        await asyncio.wait_for(slow(), timeout=0.5)
    except TimeoutError:
        show("slow call", "timed out after 0.5s")

    async def flaky(i: int) -> str:
        if i == 2:
            raise RuntimeError("boom")
        return f"ok-{i}"

    outcomes = await asyncio.gather(*(flaky(i) for i in range(4)), return_exceptions=True)
    show("outcomes (exceptions returned, not raised)", [repr(o) for o in outcomes])
    tip("return_exceptions=True: one failed document should not lose the other 99.")


def main() -> None:
    asyncio.run(main_async())


if __name__ == "__main__":
    main()

# ---------------------------------------------------------------------------
# REAL SDK SHAPE (for later)
#   from anthropic import AsyncAnthropic
#   client = AsyncAnthropic()
#   resp = await client.messages.create(model=..., max_tokens=..., messages=[...])
#
# PITFALLS
#   - Calling a blocking function (requests.get, time.sleep) inside async code
#     freezes the whole event loop. Use asyncio.to_thread(fn, ...) for those.
#   - Jupyter already runs an event loop: use `await main_async()` there,
#     not asyncio.run().
#
# EXERCISES
#   1. Add retries with backoff to limited_call (see agentkit/retry.py).
#   2. Use asyncio.as_completed to print results as soon as each finishes.
#   3. Run 3 different "tools" in parallel and combine their outputs.
# ---------------------------------------------------------------------------
