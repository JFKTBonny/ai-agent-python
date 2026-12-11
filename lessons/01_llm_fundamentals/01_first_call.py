"""
Lesson 01.01 - Your first LLM call, raw and through agentkit
============================================================

GOAL
    See the exact request/response of a chat completion, then the same call
    through agentkit's provider-neutral interface.

WHY IT MATTERS
    Frameworks hide the HTTP payload. When something breaks, you need to know
    what is actually sent: model, max_tokens, system, messages.

RUN
    python lessons/01_llm_fundamentals/01_first_call.py                    # real API
    python lessons/01_llm_fundamentals/01_first_call.py --provider groq    # Groq
    python lessons/01_llm_fundamentals/01_first_call.py --provider ollama  # local Ollama
    python lessons/01_llm_fundamentals/01_first_call.py --offline          # no key needed

KEY SKILLS
    - The 4 fields of every request: model, max_tokens, system, messages
    - Reading content blocks, stop_reason and usage from a response
    - Why we wrap the SDK in an adapter
"""

from __future__ import annotations

from agentkit import LLMResponse, Message, Usage, get_llm
from agentkit.console import is_offline, section, show, tip
from agentkit.llm import DEFAULT_MODEL, active_provider, make_llm
from agentkit.openai_compat import OpenAICompatLLM

QUESTION = "In two sentences: what is an AI agent?"


def raw_sdk_call() -> None:
    section("1. Raw SDK call")
    provider = None if is_offline() else active_provider()
    if provider in ("groq", "ollama"):
        raw_openai_compatible_call(provider)
        return

    request = {
        "model": DEFAULT_MODEL,
        "max_tokens": 200,
        "system": "You are a concise teacher.",
        "messages": [{"role": "user", "content": QUESTION}],
    }
    show("request payload", request)

    if provider is None:
        print("   (offline: request not sent)")
        return

    import anthropic

    client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from the environment
    resp = client.messages.create(**request)
    show("stop_reason", resp.stop_reason)
    show("usage", {"input": resp.usage.input_tokens, "output": resp.usage.output_tokens})
    for block in resp.content:  # content is a LIST of typed blocks
        show(f"block type={block.type}", getattr(block, "text", block))
    tip("stop_reason='max_tokens' means the answer was cut off: raise max_tokens.")


def raw_openai_compatible_call(provider: str) -> None:
    """Groq and Ollama use the OpenAI chat-completions shape: note the system
    prompt is just the first message, and the answer is in choices[0]."""
    llm = make_llm(provider)
    assert isinstance(llm, OpenAICompatLLM)
    request = {
        "model": llm.model,
        "max_tokens": 200,
        "messages": [
            {"role": "system", "content": "You are a concise teacher."},
            {"role": "user", "content": QUESTION},
        ],
    }
    show(f"request payload ({provider}, POST {llm.base_url}/chat/completions)", request)
    resp = llm.post(request)
    choice = resp["choices"][0]
    show("finish_reason", choice.get("finish_reason"))
    show("usage", resp.get("usage"))
    show("message.content", choice["message"].get("content"))
    tip("finish_reason='length' means the answer was cut off: raise max_tokens.")
    tip("Compare with the Anthropic shape: same idea, different JSON. Adapters hide this.")


def agentkit_call() -> None:
    section("2. Same call through agentkit")
    llm = get_llm(
        offline=is_offline(),
        script=[LLMResponse(
            text="An AI agent is a program that uses a language model to decide which "
                 "actions to take. It loops: think, act with tools, observe, repeat.",
            usage=Usage(25, 38),
        )],
    )
    resp = llm.complete([Message.user(QUESTION)], system="You are a concise teacher.",
                        max_tokens=200)
    show("text", resp.text)
    show("stop_reason", resp.stop_reason)
    show("usage", resp.usage)
    tip("Your app code now depends on agentkit.types, not on one vendor's JSON.")


def main() -> None:
    raw_sdk_call()
    agentkit_call()


if __name__ == "__main__":
    main()

# ---------------------------------------------------------------------------
# TIPS
#   - Set max_tokens deliberately: it caps cost AND latency.
#   - Log `usage` for every call from day one; you'll want cost dashboards later.
#   - Model names change. Keep them in config (AGENTKIT_MODEL env var).
#
# EXERCISES
#   1. Ask the same question 3 times. Are the answers identical? Why not?
#   2. Set max_tokens=10 and observe stop_reason.
#   3. Change the system prompt to "Answer like a pirate" and compare.
# ---------------------------------------------------------------------------
