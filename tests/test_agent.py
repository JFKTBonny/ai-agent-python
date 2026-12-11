from agentkit import Agent, AnthropicLLM, LLMResponse, Message, ScriptedLLM, ToolCall, ToolResult, Usage, tool


@tool
def double(x: int) -> int:
    """Double a number."""
    return 2 * x


@tool(requires_approval=True)
def delete_everything() -> str:
    """Dangerous."""
    return "deleted"


def test_agent_runs_tool_then_answers():
    llm = ScriptedLLM([
        LLMResponse("", [ToolCall("t1", "double", {"x": 21})], "tool_use", Usage(10, 5)),
        LLMResponse("The answer is 42.", usage=Usage(20, 5)),
    ])
    result = Agent(llm, tools=[double]).run("double 21")
    assert result.output == "The answer is 42."
    assert result.steps == 2
    assert result.usage == Usage(30, 10)
    # transcript: user, assistant(tool call), user(tool result), assistant(final)
    assert [m.role for m in result.messages] == ["user", "assistant", "user", "assistant"]
    assert result.messages[2].tool_results[0].content == "42"
    # the second LLM call received the tool result
    assert llm.calls[1]["messages"][-1].tool_results[0].tool_call_id == "t1"


def test_max_steps_stops_loops():
    looping = [LLMResponse("", [ToolCall(str(i), "double", {"x": 1})], "tool_use") for i in range(5)]
    result = Agent(ScriptedLLM(looping), tools=[double], max_steps=3).run("loop")
    assert result.stopped_reason == "max_steps"
    assert result.steps == 3


def test_approval_denied_by_default():
    llm = ScriptedLLM([
        LLMResponse("", [ToolCall("d", "delete_everything", {})], "tool_use"),
        LLMResponse("I was not allowed."),
    ])
    result = Agent(llm, tools=[delete_everything]).run("delete")
    tool_result = result.messages[2].tool_results[0]
    assert tool_result.is_error and "denied" in tool_result.content


def test_approval_granted():
    llm = ScriptedLLM([
        LLMResponse("", [ToolCall("d", "delete_everything", {})], "tool_use"),
        LLMResponse("Done."),
    ])
    result = Agent(llm, tools=[delete_everything], approve=lambda c: True).run("delete")
    assert result.messages[2].tool_results[0].content == "deleted"


def test_agent_as_tool_delegates():
    llm = ScriptedLLM([
        LLMResponse("", [ToolCall("o", "helper", {"task": "say hi"})], "tool_use"),  # boss
        LLMResponse("hi!"),                                                           # helper
        LLMResponse("Helper said hi!"),                                               # boss
    ])
    helper = Agent(llm, name="helper")
    boss = Agent(llm, tools=[helper.as_tool("helper", "Says hi.")])
    assert boss.run("delegate").output == "Helper said hi!"


def test_anthropic_message_conversion():
    msgs = [
        Message.user("hi"),
        Message(role="assistant", text="calling", tool_calls=[ToolCall("t", "double", {"x": 2})]),
        Message(role="user", tool_results=[ToolResult("t", "4")]),
    ]
    out = AnthropicLLM.to_provider_messages(msgs)
    assert out[0] == {"role": "user", "content": [{"type": "text", "text": "hi"}]}
    assert out[1]["content"][1] == {"type": "tool_use", "id": "t", "name": "double", "input": {"x": 2}}
    assert out[2]["content"][0]["type"] == "tool_result"
    assert out[2]["content"][0]["tool_use_id"] == "t"
