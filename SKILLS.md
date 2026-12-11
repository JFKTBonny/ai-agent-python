# Skills checklist

Use this as your progress tracker. A skill is "done" when you can do it
**without looking at the lesson**. Tick the boxes honestly; revisit the
lesson for any box you can't tick.

Each module ends with a **self-check challenge**: a small task to do from a
blank file. If you can do it in under an hour, move on.

---

## Module 00: Python foundations

**Data & JSON**
- [ ] Build and slice a conversation (list of role/content dicts) from memory
- [ ] Parse JSON defensively from messy model output
- [ ] Explain why `def f(history=[])` is a bug, and fix it

**Types & validation**
- [ ] Model a domain with `@dataclass` (incl. `frozen=True`, `default_factory`)
- [ ] Use `Protocol` to make two classes interchangeable without inheritance
- [ ] Write a pydantic model with constraints (`Field(ge=..)`, `Literal`, patterns)
- [ ] Turn a `ValidationError` into a short message a model could act on
- [ ] Read a JSON Schema produced by `model_json_schema()`

**Functions**
- [ ] Call a function with arguments from a dict (`fn(**args)`)
- [ ] Write a decorator with `functools.wraps`, and a decorator factory (`@retry(n=3)`)
- [ ] Use `inspect.signature` + `get_type_hints` to describe a function

**Data flow & concurrency**
- [ ] Write a generator that chunks text with overlap
- [ ] Run 20 async calls concurrently with a `Semaphore` limit and a timeout
- [ ] Know when to use `asyncio.to_thread`

**Reliability & hygiene**
- [ ] Classify errors: retryable vs. model mistake vs. bug
- [ ] Configure logging with levels and per-module loggers
- [ ] Keep secrets in env vars; never print or commit a key

> **Self-check:** write `@tool`-like decorator from scratch that records a
> function in a registry and generates `{"name", "description", "parameters"}`
> using pydantic's `create_model`. Validate a dict of arguments against it.

---

## Module 01: LLM fundamentals
- [ ] Name the 4 core request fields and read `stop_reason` + `usage`
- [ ] Explain why LLMs are stateless and what "memory" really is
- [ ] Estimate how input tokens (and cost) grow over a conversation
- [ ] Write a system prompt with role, task, rules, output format and data delimiters
- [ ] Use few-shot examples and **validate** outputs against an allowed set
- [ ] Stream a response and measure time-to-first-token
- [ ] Implement validate-and-repair structured output with a retry bound

> **Self-check:** an "email triage" function: input an email, output a validated
> pydantic object `{category, urgency, summary, needs_human}`, with a repair loop.
> Test it on 10 emails you write.

---

## Module 02: Tool use
- [ ] Turn a typed function into a tool with parameter descriptions
- [ ] Write the tool loop by hand (assistant turn, tool results, stop condition)
- [ ] Explain why every tool call id needs exactly one tool result
- [ ] Design tools: verb-object names, what/when/returns descriptions, enums, short outputs
- [ ] Write errors that tell the model how to fix its call

> **Self-check:** a "personal finance" tool set (`add_expense`, `list_expenses`,
> `monthly_total`) backed by a JSON file, and a hand-written loop that answers
> "How much did I spend on food this month?"

---

## Module 03: Agents
- [ ] Configure an `Agent` and read its `AgentResult` (steps, tools, usage, stop reason)
- [ ] Debug an agent from its step-by-step logs
- [ ] Combine short-term history with long-term memory tools
- [ ] Build a RAG pipeline: chunk, index, search tool, cite sources, say "I don't know"
- [ ] Debug retrieval separately from generation
- [ ] Choose between plain loop, plan-and-execute and multi-agent, and justify it
- [ ] Write delegation tasks that are self-contained (sub-agents have no shared context)

> **Self-check:** a "study buddy" agent over a folder of your own notes (RAG) that
> also has a `create_flashcard(question, answer)` tool saving to a file.

---

## Module 04: Production
- [ ] Gate irreversible tools with approval; put business limits in code
- [ ] Explain prompt injection, including via tool results and documents
- [ ] Redact PII before logging
- [ ] Stop runaway agents: `max_steps`, token budget, timeouts
- [ ] Write an eval set with expected/forbidden tools and content checks
- [ ] Track pass rate, tokens and latency; turn bug reports into eval cases
- [ ] Add tracing via middleware and estimate cost per run
- [ ] Name the top 3 cost levers for an agent

> **Self-check:** add 10 eval cases to the capstone, get ≥ 80% on the real model,
> then change one thing (prompt, tool description, or model) and compare.

---

## Capstone extensions

Pick at least two. Each one exercises a different professional skill.

| Extension | Skill practiced |
|-----------|-----------------|
| Replace BM25 with embeddings (e.g. sentence-transformers) or hybrid search | Retrieval quality |
| Expose the agent through a FastAPI endpoint with streaming | Serving agents |
| Make the agent async and handle 10 conversations concurrently | Concurrency |
| Add an LLM-as-judge eval for groundedness | Evaluation |
| Add a `create_return_label` tool with idempotency keys | Safe side effects |
| Summarise long conversations instead of trimming | Memory management |
| Add a second provider adapter (implement the `LLM` protocol) | Abstraction design |
| Route easy questions to a cheaper model, hard ones to a stronger model | Cost optimisation |
| Export traces to OpenTelemetry | Observability |

---

## Beyond this repo: what to learn next

1. **Evaluation discipline**: bigger eval sets, pass@k, judge calibration.
2. **Retrieval engineering**: embeddings, vector DBs (pgvector, Qdrant, Chroma), re-ranking.
3. **Protocols & ecosystems**: Model Context Protocol (MCP) for sharing tools across apps.
4. **Frameworks**: once you understand `agentkit`, frameworks like LangGraph,
   PydanticAI or the provider agent SDKs will read as variations of the same loop.
5. **Serving**: FastAPI, background jobs, queues, rate limiting, auth.
6. **Data & ML basics**: numpy/pandas for analysing traces and evals.
