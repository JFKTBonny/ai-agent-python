"""
Lesson 01.02 - Conversation state: the model remembers nothing
==============================================================

GOAL
    Prove that LLM APIs are stateless, then build multi-turn chat by resending
    history, and keep it bounded with ConversationMemory.

WHY IT MATTERS
    "Memory" in every chatbot and agent is just *which messages you resend*.
    Understanding this explains context-window limits, cost growth per turn,
    and why long chats get slow and expensive.

RUN
    python lessons/01_llm_fundamentals/02_conversation_state.py [--offline]
    python lessons/01_llm_fundamentals/02_conversation_state.py --chat   # interactive

KEY SKILLS
    - Building history correctly (alternating user/assistant)
    - Measuring how input tokens grow each turn
    - Trimming history safely
"""

from __future__ import annotations

import sys

from agentkit import ConversationMemory, LLMResponse, Message, Usage, get_llm
from agentkit.console import is_offline, section, show, tip

SYSTEM = "You are a friendly assistant. Keep answers under 30 words."


def demo_stateless() -> None:
    section("1. Without history the model forgets")
    llm = get_llm(is_offline(), script=[
        LLMResponse("Nice to meet you, Marco!", usage=Usage(20, 8)),
        LLMResponse("I don't know your name; you haven't told me.", usage=Usage(15, 12)),
    ])
    show("turn 1", llm.complete([Message.user("Hi, my name is Marco.")], system=SYSTEM).text)
    show("turn 2 (new list!)", llm.complete([Message.user("What's my name?")], system=SYSTEM).text)


def demo_with_history() -> None:
    section("2. With history: resend everything")
    llm = get_llm(is_offline(), script=[
        LLMResponse("Nice to meet you, Marco!", usage=Usage(20, 8)),
        LLMResponse("Your name is Marco.", usage=Usage(40, 6)),
        LLMResponse("You live in Turin, Marco.", usage=Usage(58, 8)),
    ])
    history: list[Message] = []
    for user_text in ["Hi, my name is Marco.", "What's my name?", "I live in Turin. Where do I live?"]:
        history.append(Message.user(user_text))
        resp = llm.complete(history, system=SYSTEM)
        history.append(resp.to_message())
        show(f"user: {user_text}", f"{resp.text}   [input tokens: {resp.usage.input_tokens}]")
    tip("Input tokens grow every turn: turn N pays for turns 1..N again. "
        "Prompt caching (provider feature) reduces this cost for long stable prefixes.")


def demo_trimming() -> None:
    section("3. Bounded memory")
    mem = ConversationMemory(max_messages=4)
    for i in range(5):
        mem.extend([Message.user(f"q{i}"), Message.assistant(f"a{i}")])
    show("kept", [f"{m.role}:{m.text}" for m in mem.messages])
    tip("Trimming loses facts. Alternatives: summarise old turns into the system "
        "prompt, or store facts in a long-term store and retrieve them (RAG).")


def interactive_chat() -> None:
    llm = get_llm(offline=False)
    mem = ConversationMemory(max_messages=20)
    print("Chat started. Type 'exit' to quit.")
    while (text := input("you> ").strip()) not in {"exit", "quit"}:
        msgs = [*mem.messages, Message.user(text)]
        resp = llm.complete(msgs, system=SYSTEM)
        mem.replace([*msgs, resp.to_message()])
        print(f"bot> {resp.text}")


def main() -> None:
    if "--chat" in sys.argv:
        interactive_chat()
        return
    demo_stateless()
    demo_with_history()
    demo_trimming()


if __name__ == "__main__":
    main()

# ---------------------------------------------------------------------------
# EXERCISES
#   1. In --chat mode, print the cumulative token usage after each turn.
#   2. Implement `summarise_old_turns(messages, llm)` that replaces the oldest
#      half of the history with one assistant message containing a summary.
#   3. Why must a conversation start with a user message? Try breaking it.
# ---------------------------------------------------------------------------
