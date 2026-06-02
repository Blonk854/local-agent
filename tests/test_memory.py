"""Tests for the SQLite memory store, journal, and loop persistence."""

from __future__ import annotations

from pathlib import Path

import pytest

from local_agent.agent.loop import AgentLoop, Conversation, TurnEvents
from local_agent.agent.memory import MemoryStore, append_journal, read_journal
from local_agent.config import AgentConfig
from local_agent.llm.client import LLMResult, ToolCall
from local_agent.tools import ToolContext, ToolRegistry


def test_message_log_round_trip(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path / "memory.db")
    store.create_session("s1", str(tmp_path))
    store.append_message("s1", {"role": "user", "content": "hello"})
    store.append_message(
        "s1",
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "x", "arguments": "{}"}}],
        },
    )
    store.append_message("s1", {"role": "tool", "tool_call_id": "c1", "content": "result"})

    msgs = store.load_messages("s1")
    assert msgs[0] == {"role": "user", "content": "hello"}
    assert msgs[1]["tool_calls"][0]["id"] == "c1"
    assert msgs[2] == {"role": "tool", "content": "result", "tool_call_id": "c1"}


def test_latest_project_summary_scoped_by_cwd(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path / "memory.db")
    store.create_session("s1", "/project/a")
    store.create_session("s2", "/project/b")
    store.save_summary("s1", "summary A")
    store.save_summary("s2", "summary B")

    assert store.latest_project_summary("/project/a") == "summary A"
    assert store.latest_project_summary("/project/b") == "summary B"
    assert store.latest_project_summary("/project/c") is None


def test_journal_append_and_read(tmp_path: Path) -> None:
    assert read_journal(tmp_path) == ""
    append_journal(tmp_path, "First decision.")
    append_journal(tmp_path, "Second decision.")
    text = read_journal(tmp_path)
    assert "First decision." in text
    assert "Second decision." in text
    assert "# Project Journal" in text


class _FakeLLM:
    async def stream_chat(self, messages, tools=None, on_delta=None):
        if on_delta:
            await on_delta("done")
        return LLMResult(content="done", finish_reason="stop")


@pytest.mark.asyncio
async def test_loop_persists_messages(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path / "memory.db")
    store.create_session("s1", str(tmp_path))
    loop = AgentLoop(_FakeLLM(), AgentConfig(), ToolRegistry())
    ctx = ToolContext(session_id="s1", cwd=tmp_path, config=AgentConfig(), store=store)

    await loop.run_turn(Conversation(), "hello there", TurnEvents(), ctx)

    msgs = store.load_messages("s1")
    roles = [m["role"] for m in msgs]
    assert "user" in roles and "assistant" in roles
    assert any(m["content"] == "hello there" for m in msgs)
