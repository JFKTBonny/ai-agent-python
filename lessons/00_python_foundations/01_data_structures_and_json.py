"""
Lesson 00.01 - Data structures & JSON: the shape of every LLM conversation
==========================================================================

GOAL
    Get fluent with lists, dicts, comprehensions and JSON, because every LLM
    API request and response is "a list of dicts serialised as JSON".

WHY IT MATTERS FOR AI
    A chat request is literally:
        {"model": "...", "messages": [{"role": "user", "content": "Hi"}]}
    If you can build, slice, filter and (de)serialise this comfortably,
    80% of "LLM plumbing" stops being mysterious.

RUN
    python lessons/00_python_foundations/01_data_structures_and_json.py

KEY SKILLS
    - Build nested dict/list structures
    - Comprehensions for filtering/transforming messages
    - json.dumps / json.loads, and handling bad JSON from a model
    - Copy vs reference (a classic source of agent bugs)
"""

import copy
import json

from agentkit.console import section, show, tip


def main() -> None:
    # ------------------------------------------------------------------ #
    section("1. A conversation is a list of dicts")
    conversation = [
        {"role": "user", "content": "What's the capital of Italy?"},
        {"role": "assistant", "content": "Rome."},
        {"role": "user", "content": "And its population?"},
    ]
    show("number of turns", len(conversation))
    show("last user message", conversation[-1]["content"])
    tip("Index -1 is 'the latest message': you will use it constantly.")

    # ------------------------------------------------------------------ #
    section("2. Comprehensions: filter and transform in one line")
    user_texts = [m["content"] for m in conversation if m["role"] == "user"]
    show("only user texts", user_texts)

    lengths = {i: len(m["content"]) for i, m in enumerate(conversation)}
    show("chars per message (dict comprehension)", lengths)
    tip("Rough rule: 1 token ~ 4 English characters. Useful for quick cost estimates.")
    approx_tokens = sum(len(m["content"]) for m in conversation) // 4
    show("approx tokens in this conversation", approx_tokens)

    # ------------------------------------------------------------------ #
    section("3. Safe access with .get() and defaults")
    tool_message = {"role": "assistant", "content": ""}  # no 'tool_calls' key
    calls = tool_message.get("tool_calls", [])
    show("tool calls (missing key -> default [])", calls)
    tip("API responses are not always complete. Prefer .get(key, default) over [key]"
        " when a field is optional.")

    # ------------------------------------------------------------------ #
    section("4. JSON round trip")
    payload = {"model": "claude-sonnet-5-5", "max_tokens": 256, "messages": conversation}
    as_text = json.dumps(payload, ensure_ascii=False)
    show("serialised length (bytes-ish)", len(as_text))
    back = json.loads(as_text)
    show("round trip equal?", back == payload)

    # ------------------------------------------------------------------ #
    section("5. Models produce *almost* JSON. Parse defensively.")
    model_outputs = [
        '{"city": "Rome", "population": 2800000}',
        'Sure! Here it is:\n```json\n{"city": "Rome"}\n```',
        "{'city': 'Rome'}",  # single quotes: invalid JSON
    ]
    for raw in model_outputs:
        show("parsed", parse_json_loose(raw))
    tip("Even better than parsing: ask for structured output with a schema "
        "(see lesson 01.04) and validate with pydantic (lesson 00.03).")

    # ------------------------------------------------------------------ #
    section("6. Copy vs reference: a classic agent bug")
    history = [{"role": "user", "content": "hi"}]
    alias = history                    # same object!
    shallow = list(history)            # new list, same inner dicts
    deep = copy.deepcopy(history)      # fully independent
    history[0]["content"] = "CHANGED"
    show("alias sees change", alias[0]["content"])
    show("shallow copy sees change (shared dict!)", shallow[0]["content"])
    show("deep copy is safe", deep[0]["content"])
    tip("Never use a mutable default argument like def f(history=[]). "
        "It is shared between calls and leaks memory across conversations.")


def parse_json_loose(text: str) -> dict | None:
    """Extract the first JSON object from model text. Returns None on failure."""
    # 1) Try the whole string.
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    # 2) Try the substring between the first '{' and the last '}'.
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        try:
            return json.loads(text[start : end + 1])
        except json.JSONDecodeError:
            return None
    return None


if __name__ == "__main__":
    main()

# ---------------------------------------------------------------------------
# PITFALLS
#   - json.dumps fails on datetime/set/custom objects: pass default=str.
#   - ensure_ascii=False keeps accents readable ("città" not "citt\\u00e0").
#   - dict order is insertion order (Python 3.7+): you can rely on it.
#
# EXERCISES
#   1. Write `last_n_turns(conversation, n)` that returns the last n messages
#      but always starts with a "user" message.
#   2. Write `count_by_role(conversation) -> dict[str, int]` with a
#      comprehension or collections.Counter.
#   3. Extend parse_json_loose to also handle a top-level JSON *array*.
# ---------------------------------------------------------------------------
