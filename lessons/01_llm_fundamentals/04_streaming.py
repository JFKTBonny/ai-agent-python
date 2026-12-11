"""
Lesson 01.04 - Streaming responses
==================================

GOAL
    Show tokens as they are generated instead of waiting for the full answer.

WHY IT MATTERS
    A 15-second answer feels instant when the first words appear after 0.5 s.
    Streaming is about *perceived* latency, and it builds on generators
    (lesson 00.05).

RUN
    python lessons/01_llm_fundamentals/04_streaming.py [--offline | --provider groq|ollama]

KEY SKILLS
    - Consuming a text stream with a for-loop
    - Measuring time-to-first-token (TTFT) vs total time
"""

from __future__ import annotations

import time
from collections.abc import Iterator

from agentkit import Message, active_provider, make_llm
from agentkit.console import is_offline, section, show, tip


def offline_stream(text: str) -> Iterator[str]:
    time.sleep(0.4)  # simulated time to first token
    for word in text.split(" "):
        time.sleep(0.04)
        yield word + " "


def main() -> None:
    section("Streaming an answer")
    prompt = "Explain in 4 short bullet points why agents need tools."
    if is_offline():
        stream = offline_stream("- Models cannot see live data. - They cannot act on the "
                                "world. - Math and code are more reliable in tools. - Tools "
                                "make outputs verifiable.")
    else:
        provider = active_provider()
        assert provider is not None  # is_offline() was False
        stream = make_llm(provider).stream_text([Message.user(prompt)], max_tokens=300)

    t0 = time.perf_counter()
    ttft = None
    parts: list[str] = []
    for chunk in stream:
        if ttft is None:
            ttft = time.perf_counter() - t0
        print(chunk, end="", flush=True)
        parts.append(chunk)
    total = time.perf_counter() - t0
    print("\n")
    show("time to first token (s)", round(ttft or 0, 2))
    show("total time (s)", round(total, 2))
    show("characters", len("".join(parts)))
    tip("Stream to users; don't stream when another program parses the output.")


if __name__ == "__main__":
    main()

# ---------------------------------------------------------------------------
# EXERCISES
#   1. Stop the stream early when the text contains "STOP" (break the loop).
#   2. Build a FastAPI endpoint returning StreamingResponse(stream).
# ---------------------------------------------------------------------------
