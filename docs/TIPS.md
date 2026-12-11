# Tips, pitfalls, debugging & glossary

## Top 15 tips for building agents

1. **Start with one agent, few tools.** Add complexity only when an eval shows you need it.
2. **Write the eval set before tuning the prompt.** Otherwise you're optimising by feel.
3. **Tools are prompts.** Names, descriptions and parameter docs decide whether the model uses them well.
4. **Return less from tools.** Short, readable, relevant. Big outputs cost tokens and confuse the model.
5. **Errors should teach.** "No order NW-99; ids look like NW-1234" beats "404".
6. **Validate everything the model produces** (tool args, JSON, labels). Prompts reduce errors; code prevents them.
7. **Put rules in code.** Refund limits, permissions, rate limits: enforced in Python, not requested in the prompt.
8. **Bound everything.** Steps, tokens, time, retries, memory.
9. **Log every step from day one** (redacted). You can't debug what you can't see.
10. **Delimit untrusted text** with tags and say it's data. Assume documents and web pages contain injections.
11. **Prefer parallel tool calls** for independent lookups: fewer steps, lower latency.
12. **Pin SDK versions** and keep model names in config.
13. **Use the smallest model that passes your evals**; route hard cases to bigger models.
14. **Make side effects idempotent** (request ids), because retries happen.
15. **Read the transcript.** When an agent misbehaves, the answer is usually visible in the messages.

## Common pitfalls

| Symptom | Likely cause | Fix |
|---------|--------------|-----|
| API error about tool results / unexpected `tool_use_id` | A tool call without a matching result, or memory trimming split them | One result per call id; trim on user-message boundaries (`ConversationMemory` does this) |
| Agent loops calling the same tool | Tool output unclear or error message unhelpful | Make the output explicit ("No results for X. Try Y."); lower `max_steps` |
| Agent answers without using tools | Description doesn't say *when* to use it; prompt doesn't require it | "Use X before answering any question about Y"; add eval case with `expected_tools` |
| Confident wrong facts in RAG answers | Right chunk not retrieved, or prompt allows outside knowledge | Test retrieval alone; "answer only from passages"; require citations |
| Output cut off mid-sentence | `stop_reason == "max_tokens"` | Raise `max_tokens`, or ask for shorter answers |
| Costs growing fast | History + tool outputs resent every step | Trim/summarise, truncate tool outputs, caching, smaller model |
| Works in testing, fails for users | Eval set too small / too easy | Add real user inputs and every bug report as eval cases |
| `RuntimeError: This event loop is already running` | `asyncio.run()` inside Jupyter | Use `await main()` in notebooks |
| Pydantic `AttributeError: parse_obj` | Old v1 tutorial | v2: `model_validate`, `model_dump`, `model_json_schema` |

## Debugging an agent: a checklist

1. Turn on logs: `logging.basicConfig(level=logging.INFO)` (agentkit logs every step and tool call).
2. Print the full transcript: `for m in result.messages: print(m)`.
3. Check the tool **schemas** the model saw: `[t.schema() for t in agent.registry.tools]`.
4. Re-run the failing step with `ScriptedLLM` to isolate your code from model randomness.
5. Test the tool directly with the exact arguments the model sent.
6. For RAG: run `index.search(query)` with the model's query. Was the right passage there?
7. Fix, then add the case to the eval set so it stays fixed.

## Python features you'll use constantly in AI code

```python
fn(**args)                                   # call a tool with model-provided args
[m for m in msgs if m["role"] == "user"]     # filter messages
data.get("key", default)                     # optional fields in API responses
@functools.wraps(fn)                         # decorators that keep signatures
await asyncio.gather(*tasks)                 # parallel LLM calls
async with semaphore:                        # rate limiting
Model.model_validate_json(text)              # pydantic: parse + validate
Annotated[int, Field(ge=1, description=..)]  # documented, constrained parameters
Path(__file__).resolve().parent / "data"     # portable file paths
yield chunk                                  # streaming and chunking
```

## Glossary

- **Agent**: an LLM in a loop that chooses tools, observes results and decides when it's done.
- **Tool / function calling**: the model outputs a structured request to call a function you defined; you run it and return the result.
- **JSON Schema**: a standard description of the shape of JSON data; how tools describe their parameters.
- **Context window**: the maximum tokens (input + output) a model can handle in one call.
- **Token**: the unit models read and write; roughly 3/4 of an English word.
- **System prompt**: instructions that frame the whole conversation (role, rules, format).
- **Few-shot**: including example inputs/outputs in the prompt.
- **Structured output**: model output constrained or validated against a schema.
- **RAG (Retrieval-Augmented Generation)**: retrieve relevant documents and give them to the model as context.
- **Chunking**: splitting documents into retrievable passages.
- **BM25**: a classic keyword ranking function; strong baseline for search.
- **Embedding**: a vector representing the meaning of text; enables semantic search.
- **Hybrid search**: combining keyword (BM25) and embedding scores.
- **ReAct**: "reason + act", the step-by-step tool loop.
- **Plan-and-execute**: make an explicit plan first, then execute steps.
- **Orchestrator / sub-agent**: an agent that delegates tasks to specialist agents.
- **Human-in-the-loop (HITL)**: a person approves certain actions before they run.
- **Prompt injection**: untrusted text that tries to override your instructions.
- **Guardrail**: a check around the model (input, output, or action) enforced by code.
- **Eval / evaluation**: a repeatable test set measuring agent quality.
- **LLM-as-judge**: using a model to grade outputs against a rubric.
- **Trace / span**: a structured record of one run / one step, with timing and metadata.
- **Idempotency**: running an operation twice has the same effect as running it once.
- **Prompt caching**: provider feature that makes re-sending a long identical prefix cheaper and faster.
- **MCP (Model Context Protocol)**: an open standard for exposing tools and data to AI applications.
