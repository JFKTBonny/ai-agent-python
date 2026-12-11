# AI Agents in Python: from foundations to production

A hands-on course repo for building AI agents with Python. You start with the
Python skills that AI work actually depends on, then build up to tool-using,
retrieval-augmented, guarded, evaluated agents. Everything sits on one small,
readable framework (`agentkit`, about 1,200 lines with comments) that you can fully understand.

**Every lesson runs offline** with scripted model responses, so you can study
the mechanics for free. Add an API key and the same code talks to a real model.

```
ai-agents-python/
├── agentkit/                 # the framework, built from the lessons' ideas
│   ├── types.py              #   provider-neutral Message / ToolCall / LLMResponse
│   ├── llm.py                #   LLM protocol, AnthropicLLM, ScriptedLLM, provider selection
│   ├── openai_compat.py      #   Groq + Ollama adapter (OpenAI-compatible, stdlib only)
│   ├── tools.py              #   @tool decorator -> JSON schema, safe execution
│   ├── agent.py              #   the agent loop, approvals, agent-as-tool
│   ├── memory.py             #   bounded conversation memory
│   ├── retrieval.py          #   chunking + BM25 search for RAG (pure Python)
│   ├── middleware.py         #   TracingLLM (cost/latency), BudgetLLM
│   ├── guards.py             #   PII redaction, prompt-injection heuristics
│   ├── evals.py              #   evaluation harness
│   └── retry.py, console.py
├── lessons/
│   ├── 00_python_foundations/   8 lessons, no API needed
│   ├── 01_llm_fundamentals/     5 lessons
│   ├── 02_tool_use/             3 lessons
│   ├── 03_agents/               5 lessons
│   └── 04_production/           3 lessons
├── capstone/support_agent/   # a complete support agent using everything
├── data/                     # knowledge-base docs for RAG (fictional company)
├── tests/                    # 57 tests, incl. "every lesson runs" smoke test
├── SKILLS.md                 # skills checklist: what you should master per module
└── docs/TIPS.md              # tips, pitfalls, debugging guide, glossary
```

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
make test                                              # 57 tests, fully offline
python lessons/00_python_foundations/01_data_structures_and_json.py
```

To use a real model, pick a provider: Anthropic, Groq (cloud) or Ollama (local):

```bash
cp .env.example .env && set -a && source .env && set +a   # after filling in .env, or:

export ANTHROPIC_API_KEY=...                               # Anthropic
python lessons/03_agents/01_first_agent.py

export GROQ_API_KEY=...                                    # Groq
python lessons/03_agents/01_first_agent.py --provider groq

ollama serve & ollama pull llama3.1                        # Ollama, no key
python lessons/03_agents/01_first_agent.py --provider ollama
```

Choosing a provider: `--provider NAME` on the command line wins, then
`AGENTKIT_PROVIDER`, then whichever key is set (`ANTHROPIC_API_KEY` first, then
`GROQ_API_KEY`). Models come from `AGENTKIT_MODEL` (Anthropic), `GROQ_MODEL` and
`OLLAMA_MODEL`. With nothing configured, or with `--offline`, lessons use
scripted responses.

Small local models make more tool-calling mistakes than large hosted ones. That's
a useful lesson in itself: watch how the agent recovers from validation errors.

Requires Python 3.12+.

## Learning path

Do the lessons in order. Each file has the same structure: **GOAL**,
**WHY IT MATTERS**, **KEY SKILLS**, runnable sections with **TIPs**, then
**PITFALLS** and **EXERCISES** at the bottom. Read the code, run it, then do
the exercises: that is where the learning happens.

### Module 00: Python foundations for AI (no API key needed)

| # | Lesson | What you learn | Used later in |
|---|--------|----------------|---------------|
| 01 | Data structures & JSON | Messages are lists of dicts; defensive JSON parsing; copy vs reference | everywhere |
| 02 | Type hints & dataclasses | Typed domain objects, frozen values, `Protocol` | `types.py`, `llm.py` |
| 03 | Pydantic | Validation, coercion, JSON Schema generation | `tools.py`, structured output |
| 04 | Functions & decorators | `**kwargs`, closures, decorators, `inspect` | `@tool`, `@retry` |
| 05 | Iterators & generators | Streaming, chunking for RAG, batching | streaming, `retrieval.py` |
| 06 | async/await | `gather`, semaphores for rate limits, timeouts | parallel LLM calls |
| 07 | Errors, retries, logging | Error taxonomy, backoff, observable agents | `retry.py`, `agent.py` |
| 08 | Config & secrets | Env vars, `.env`, typed settings, project hygiene | all real API use |

### Module 01: LLM fundamentals

| # | Lesson | What you learn |
|---|--------|----------------|
| 01 | First call | Raw request/response vs. the agentkit adapter |
| 02 | Conversation state | Statelessness, history, token growth, trimming |
| 03 | Prompt engineering | System prompts, XML-delimited input, few-shot, validating output |
| 04 | Streaming | Time-to-first-token, consuming streams |
| 05 | Structured output | Schema + pydantic + self-repair loop |

### Module 02: Tool use

| # | Lesson | What you learn |
|---|--------|----------------|
| 01 | Tool schemas | `@tool`, generated schemas, safe execution of model calls |
| 02 | Manual tool loop | Write the agent loop by hand before using `Agent` |
| 03 | Tool design | The rules that make tools easy for models to use |

### Module 03: Agents

| # | Lesson | What you learn |
|---|--------|----------------|
| 01 | First agent | `Agent`, `AgentResult`, parallel tool calls, tracing steps |
| 02 | Memory | Short-term (history) vs. long-term (persistent facts as tools) |
| 03 | RAG agent | Chunk, index, search tool, grounded answers with citations |
| 04 | Plan-and-execute | Typed plans, step executor, synthesis; when to plan |
| 05 | Multi-agent | Orchestrator + specialists via `Agent.as_tool()`; when it's worth it |

### Module 04: Production

| # | Lesson | What you learn |
|---|--------|----------------|
| 01 | Guardrails & approval | Human/policy approval, injection screening, PII redaction, budgets |
| 02 | Evaluations | Eval cases, pass rates, reading failures |
| 03 | Observability & cost | Middleware tracing, JSONL traces, cost levers |

### Capstone: Nordwind support agent

```bash
make demo                                   # scripted offline run
python -m capstone.support_agent.app        # chat with it (API key)
make evals                                  # eval suite against the real model
```

RAG over policies, order lookup, refunds gated by business rules in code,
injection screening, PII-safe logs, memory, tracing and a token budget.
Suggested extensions are in [SKILLS.md](SKILLS.md#capstone-extensions).

## Design principles (the "consistency rules" of this repo)

1. **One vocabulary.** Agent code speaks `agentkit.types`; only adapters speak provider JSON.
2. **Tools never crash the agent.** Every failure becomes a `ToolResult(is_error=True)` the model can read and fix.
3. **Rules in code, not prompts.** Limits and approvals are enforced by Python the model can't talk around.
4. **Everything bounded.** `max_steps`, `max_tokens`, token budgets, trimmed memory.
5. **Everything testable offline.** `ScriptedLLM` makes agent logic deterministic in tests and CI.
6. **Same lesson template everywhere.** Goal, why, skills, sections with tips, pitfalls, exercises.

## Switching model provider

Built in: `AnthropicLLM` (llm.py) and `OpenAICompatLLM` (openai_compat.py), which
serves Groq and Ollama and works with any other OpenAI-compatible server
(`OpenAICompatLLM(base_url, model, api_key)`).

For anything else, implement one class with a
`complete(messages, *, system, tools, max_tokens) -> LLMResponse` method that converts
to and from your provider's format, using either adapter as the template. Nothing
else changes: that's the point of the `LLM` protocol.

## Commands

| Command | Does |
|---------|------|
| `make test` | unit tests + every lesson runs offline |
| `make check` | ruff + mypy + tests (run before committing) |
| `make lessons` | run all lessons in order, offline |
| `make demo` / `make evals` | capstone demo / real-model evals |

Next: read [SKILLS.md](SKILLS.md) to see what you should be able to do after each module,
and [docs/TIPS.md](docs/TIPS.md) for the tips, pitfalls and debugging guide.
