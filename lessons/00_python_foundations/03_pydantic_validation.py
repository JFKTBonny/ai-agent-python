"""
Lesson 00.03 - Pydantic: never trust data, especially from an LLM
=================================================================

GOAL
    Validate and coerce untrusted data, and generate JSON Schema from Python.

WHY IT MATTERS FOR AI
    Pydantic is the single most important library in the Python AI stack:
      - It validates the arguments a model sends to your tools.
      - It generates the JSON Schema that *describes* your tools to the model.
      - It parses structured outputs ("give me JSON matching this shape").
    `agentkit/tools.py` uses exactly these features.

RUN
    python lessons/00_python_foundations/03_pydantic_validation.py

KEY SKILLS
    - BaseModel, Field constraints, Literal enums
    - model_validate / model_validate_json / model_dump
    - model_json_schema() -> what the LLM sees
    - Turning ValidationError into feedback the model can act on
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, ValidationError, field_validator

from agentkit.console import section, show, tip


class WeatherQuery(BaseModel):
    """Arguments for a weather tool."""

    city: str = Field(min_length=2, description="City name, e.g. 'Rome'")
    unit: Literal["celsius", "fahrenheit"] = Field("celsius", description="Temperature unit")
    days: int = Field(1, ge=1, le=7, description="Forecast length in days")

    @field_validator("city")
    @classmethod
    def strip_and_title(cls, v: str) -> str:
        return v.strip().title()


class Ticket(BaseModel):
    """A support ticket extracted from a customer email (structured output)."""

    summary: str = Field(max_length=120)
    priority: Literal["low", "medium", "high"]
    tags: list[str] = []


def main() -> None:
    section("1. Valid input + coercion")
    q = WeatherQuery.model_validate({"city": "  milan ", "days": "3"})
    show("parsed", q)
    tip("'3' (string) became 3 (int). LLMs often send numbers as strings: "
        "pydantic quietly fixes that.")

    section("2. Invalid input -> precise errors")
    try:
        WeatherQuery.model_validate({"city": "X", "unit": "kelvin", "days": 30})
    except ValidationError as exc:
        for err in exc.errors(include_url=False):
            show(".".join(map(str, err["loc"])), err["msg"])
    tip("Send these messages back to the model as a tool error. Models are very "
        "good at fixing their arguments when told exactly what was wrong.")

    section("3. JSON Schema: what the model actually reads")
    show("WeatherQuery schema", WeatherQuery.model_json_schema())
    tip("Field descriptions are prompt engineering. Write them for the model, "
        "with examples and units.")

    section("4. Parsing a structured LLM output")
    llm_json = '{"summary": "Refund not received", "priority": "high", "tags": ["billing"]}'
    ticket = Ticket.model_validate_json(llm_json)
    show("ticket", ticket)
    show("back to dict", ticket.model_dump())


if __name__ == "__main__":
    main()

# ---------------------------------------------------------------------------
# PITFALLS
#   - Pydantic v2 API: model_validate / model_dump (v1 used parse_obj / dict).
#     Many old tutorials still show v1. This repo uses v2 only.
#   - Keep schemas small and flat: deep nesting increases model mistakes.
#   - Literal[...] beats free text for anything with a fixed set of values.
#
# EXERCISES
#   1. Add `country: str | None = None` to WeatherQuery and inspect the schema.
#   2. Write a model `Invoice(total: float > 0, currency: 3 uppercase letters)`
#      using Field(gt=0) and Field(pattern=r"^[A-Z]{3}$").
#   3. Write `errors_for_llm(exc) -> str` that formats a ValidationError as one
#      short, readable sentence per error.
# ---------------------------------------------------------------------------
