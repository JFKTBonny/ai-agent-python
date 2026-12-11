"""
Lesson 01.05 - Structured output: validate and self-repair
==========================================================

GOAL
    Get reliable, typed data out of a model: schema in the prompt, pydantic
    validation, and an automatic repair loop when validation fails.

WHY IT MATTERS
    Agents chain steps. If step 1 returns malformed data, step 2 crashes.
    "Validate -> send errors back -> retry" is one of the most useful
    patterns in applied AI.

RUN
    python lessons/01_llm_fundamentals/05_structured_output.py [--offline]

KEY SKILLS
    - Putting a JSON Schema in the prompt
    - Validating with pydantic, extracting JSON from text
    - A bounded repair loop
"""

from __future__ import annotations

import json
from typing import Literal, TypeVar

from pydantic import BaseModel, Field, ValidationError

from agentkit import LLM, LLMResponse, Message, get_llm
from agentkit.console import is_offline, section, show, tip

T = TypeVar("T", bound=BaseModel)


class Contact(BaseModel):
    name: str
    email: str = Field(pattern=r"^[^@\s]+@[^@\s]+\.[a-z]{2,}$")
    company: str | None = None
    intent: Literal["sales", "support", "partnership", "other"]


def extract(llm: LLM, model_cls: type[T], text: str, max_attempts: int = 3) -> T:
    schema = json.dumps(model_cls.model_json_schema())
    system = ("Extract data from the user's text. Reply with ONE JSON object that "
              f"matches this JSON Schema, and nothing else:\n{schema}")
    messages = [Message.user(f"<text>{text}</text>")]
    for attempt in range(1, max_attempts + 1):
        resp = llm.complete(messages, system=system, max_tokens=400)
        raw = resp.text
        start, end = raw.find("{"), raw.rfind("}")
        try:
            return model_cls.model_validate_json(raw[start : end + 1] if start != -1 else raw)
        except ValidationError as exc:
            problems = "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}"
                                 for e in exc.errors(include_url=False))
            print(f"   attempt {attempt} invalid -> {problems}")
            messages += [resp.to_message(),
                         Message.user(f"Your JSON was invalid: {problems}. "
                                      "Return the corrected JSON only.")]
    raise ValueError(f"Could not get valid {model_cls.__name__} after {max_attempts} attempts")


def main() -> None:
    section("Extract a typed Contact from free text")
    email_text = ("Hi, I'm Giulia Bianchi from Acme Robotics. We'd like a quote "
                  "for 50 licences. Reach me at giulia.bianchi(at)acme.io")
    llm = get_llm(is_offline(), script=[
        # 1st try: the model copies the obfuscated email -> fails the regex
        LLMResponse('{"name": "Giulia Bianchi", "email": "giulia.bianchi(at)acme.io", '
                    '"company": "Acme Robotics", "intent": "sales"}'),
        # 2nd try after feedback
        LLMResponse('{"name": "Giulia Bianchi", "email": "giulia.bianchi@acme.io", '
                    '"company": "Acme Robotics", "intent": "sales"}'),
    ])
    contact = extract(llm, Contact, email_text)
    show("contact", contact.model_dump())
    tip("Many providers also offer native structured outputs / forced tool use "
        "that guarantees schema-valid JSON. Keep validation anyway: 'valid "
        "JSON' is not the same as 'correct values'.")


if __name__ == "__main__":
    main()

# ---------------------------------------------------------------------------
# EXERCISES
#   1. Make `extract` generic for a list: list[Contact] from a text with 3 people.
#      Hint: wrap it in `class Contacts(BaseModel): items: list[Contact]`.
#   2. Count how many attempts are needed on 20 real emails. That's your
#      first reliability metric.
# ---------------------------------------------------------------------------
