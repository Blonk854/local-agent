"""Unit tests for the agent loop using a fake LLM client (no LM Studio needed)."""

from __future__ import annotations

from pathlib import Path

import pytest

from local_agent.agent.loop import AgentLoop, Conversation, TurnEvents
from local_agent.config import AgentConfig
from local_agent.llm.client import LLMResult, ToolCall
from local_agent.tools import Tool, ToolContext, ToolRegistry, ToolResult


class _FakeLLM:
    """Stand-in for LLMClient that streams a canned reply in two deltas."""

    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.received_messages: list[dict] | None = None

    async def stream_chat(self, messages, tools=None, on_delta=None):
        self.received_messages = list(messages)
        mid = len(self.reply) // 2
        for piece in (self.reply[:mid], self.reply[mid:]):
            if on_delta is not None:
                await on_delta(piece)
        return LLMResult(content=self.reply, finish_reason="stop")


class _ScriptedLLM:
    """Returns a pre-scripted sequence of LLMResults across calls."""

    def __init__(self, results: list[LLMResult]) -> None:
        self.results = list(results)
        self.call_count = 0

    async def stream_chat(self, messages, tools=None, on_delta=None):
        self.call_count += 1
        result = self.results.pop(0)
        if result.content and on_delta is not None:
            await on_delta(result.content)
        return result


class _EchoTool(Tool):
    name = "echo"
    description = "Echo the given text back."
    parameters = {
        "type": "object",
        "properties": {"text": {"type": "string"}},
        "required": ["text"],
    }

    async def run(self, args, ctx):
        return ToolResult(content=f"echoed: {args['text']}")


class _RecordingEvents(TurnEvents):
    def __init__(self) -> None:
        self.starts: list[str] = []
        self.ends: list[tuple[str, bool]] = []

    async def on_tool_start(self, call):
        self.starts.append(call.name)

    async def on_tool_end(self, call, result):
        self.ends.append((call.name, result.is_error))


@pytest.mark.asyncio
async def test_run_turn_streams_and_records_history() -> None:
    fake = _FakeLLM("Hello there.")
    loop = AgentLoop(fake, AgentConfig())
    convo = Conversation()

    deltas: list[str] = []

    class _TextEvents(TurnEvents):
        async def on_text(self, delta: str) -> None:
            deltas.append(delta)

    result = await loop.run_turn(convo, "hi", _TextEvents())

    assert result == "Hello there."
    assert "".join(deltas) == "Hello there."
    # System prompt + user + assistant recorded.
    assert convo.messages[0]["role"] == "system"
    assert convo.messages[1] == {"role": "user", "content": "hi"}
    assert convo.messages[2] == {"role": "assistant", "content": "Hello there."}
    # The LLM saw the system prompt and the user message.
    assert fake.received_messages[0]["role"] == "system"


@pytest.mark.asyncio
async def test_tool_call_round_trip() -> None:
    llm = _ScriptedLLM(
        [
            LLMResult(
                tool_calls=[ToolCall(id="c1", name="echo", arguments='{"text": "hi"}')],
                finish_reason="tool_calls",
            ),
            LLMResult(content="All done.", finish_reason="stop"),
        ]
    )
    loop = AgentLoop(llm, AgentConfig(), ToolRegistry([_EchoTool()]))
    convo = Conversation()
    events = _RecordingEvents()
    ctx = ToolContext(session_id="t", cwd=Path("."), config=AgentConfig())

    out = await loop.run_turn(convo, "echo hi", events, ctx)

    assert out == "All done."
    assert events.starts == ["echo"]
    assert events.ends == [("echo", False)]
    # The tool result was fed back as a tool-role message.
    assert any(
        m.get("role") == "tool" and "echoed: hi" in m.get("content", "") for m in convo.messages
    )
    assert llm.call_count == 2


@pytest.mark.asyncio
async def test_tool_call_invalid_arguments_reported() -> None:
    llm = _ScriptedLLM(
        [
            LLMResult(
                tool_calls=[ToolCall(id="c1", name="echo", arguments="{}")],
                finish_reason="tool_calls",
            ),
            LLMResult(content="Recovered.", finish_reason="stop"),
        ]
    )
    loop = AgentLoop(llm, AgentConfig(), ToolRegistry([_EchoTool()]))
    convo = Conversation()
    events = _RecordingEvents()
    ctx = ToolContext(session_id="t", cwd=Path("."), config=AgentConfig())

    out = await loop.run_turn(convo, "echo with no args", events, ctx)

    assert out == "Recovered."
    assert events.ends == [("echo", True)]
    assert any(
        m.get("role") == "tool" and "ERROR" in m.get("content", "") for m in convo.messages
    )
