"""Groq/Ollama adapter (OpenAI-compatible) and provider selection, fully offline:
a tiny local HTTP server plays the provider."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from agentkit import Agent, Message, OpenAICompatLLM, ScriptedLLM, ToolCall, ToolResult, get_llm, tool
from agentkit import llm as llm_mod


@tool
def get_weather(city: str) -> str:
    """Get the weather for a city."""
    return f"sunny in {city}"


class FakeProvider(BaseHTTPRequestHandler):
    replies: list[bytes] = []
    requests: list[dict] = []

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        FakeProvider.requests.append({"body": body, "auth": self.headers.get("Authorization")})
        reply = FakeProvider.replies.pop(0)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream" if body.get("stream") else "application/json")
        self.end_headers()
        self.wfile.write(reply)

    def log_message(self, *args):
        pass


@pytest.fixture
def server():
    FakeProvider.replies, FakeProvider.requests = [], []
    srv = HTTPServer(("127.0.0.1", 0), FakeProvider)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_port}/v1"
    srv.shutdown()


def _reply(message: dict, finish: str) -> bytes:
    return json.dumps({"choices": [{"message": message, "finish_reason": finish}],
                       "usage": {"prompt_tokens": 10, "completion_tokens": 5}}).encode()


def test_agent_tool_loop_over_openai_compatible_api(server):
    FakeProvider.replies = [
        _reply({"content": None, "tool_calls": [{"id": "c1", "type": "function", "function": {
            "name": "get_weather", "arguments": '{"city": "Rome"}'}}]}, "tool_calls"),
        _reply({"content": "It is sunny in Rome."}, "stop"),
    ]
    llm = OpenAICompatLLM(server, model="test-model", api_key="k")
    result = Agent(llm, tools=[get_weather], system="Be brief.").run("Weather in Rome?")

    assert result.output == "It is sunny in Rome."
    assert result.usage.input_tokens == 20
    first, second = (r["body"] for r in FakeProvider.requests)
    assert FakeProvider.requests[0]["auth"] == "Bearer k"
    assert first["messages"][0] == {"role": "system", "content": "Be brief."}
    assert first["tools"][0]["function"]["name"] == "get_weather"
    assert second["messages"][-1] == {"role": "tool", "tool_call_id": "c1", "content": "sunny in Rome"}
    assert second["messages"][-2]["tool_calls"][0]["function"]["arguments"] == '{"city": "Rome"}'


def test_stream_text(server):
    chunks = [{"choices": [{"delta": {"content": "Hel"}}]}, {"choices": [{"delta": {"content": "lo"}}]}]
    FakeProvider.replies = ["".join(f"data: {json.dumps(c)}\n\n" for c in chunks).encode()
                            + b"data: [DONE]\n\n"]
    llm = OpenAICompatLLM(server, model="m")
    assert "".join(llm.stream_text([Message.user("hi")])) == "Hello"


def test_error_results_and_bad_arguments():
    msgs = OpenAICompatLLM.to_provider_messages(
        [Message(role="user", tool_results=[ToolResult("c1", "boom", True)])])
    assert msgs == [{"role": "tool", "tool_call_id": "c1", "content": "ERROR: boom"}]
    resp = OpenAICompatLLM.from_provider_response({"choices": [{"finish_reason": "stop", "message": {
        "tool_calls": [{"function": {"name": "x", "arguments": "not json"}}]}}]})
    assert resp.stop_reason == "tool_use" and resp.tool_calls[0].arguments == {}
    assert isinstance(resp.tool_calls[0], ToolCall) and resp.tool_calls[0].id


@pytest.fixture
def clean_env(monkeypatch):
    for var in ("ANTHROPIC_API_KEY", "GROQ_API_KEY", "AGENTKIT_PROVIDER"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(llm_mod.sys, "argv", ["lesson.py"])
    return monkeypatch


def test_provider_selection(clean_env):
    assert llm_mod.active_provider() is None
    assert isinstance(get_llm(), ScriptedLLM)
    clean_env.setenv("GROQ_API_KEY", "g")
    assert llm_mod.active_provider() == "groq"
    clean_env.setenv("ANTHROPIC_API_KEY", "a")
    assert llm_mod.active_provider() == "anthropic"
    clean_env.setenv("AGENTKIT_PROVIDER", "Ollama")
    assert llm_mod.active_provider() == "ollama"
    clean_env.setattr(llm_mod.sys, "argv", ["lesson.py", "--provider", "groq"])
    assert llm_mod.active_provider() == "groq"
    llm = get_llm()
    assert isinstance(llm, OpenAICompatLLM) and llm.provider == "groq"
    clean_env.setattr(llm_mod.sys, "argv", ["lesson.py", "--provider=nope"])
    with pytest.raises(ValueError, match="Unknown provider"):
        llm_mod.active_provider()
