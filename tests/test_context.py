"""Tests for the context manager (token budgeting + compaction)."""

from __future__ import annotations

import pytest

from local_agent.agent.context import ContextManager
from local_agent.config import AgentConfig


def _small_config() -> AgentConfig:
    cfg = AgentConfig()
    cfg.llm.context_window = 200
    cfg.context.response_reserve_tokens = 50
    cfg.context.trigger_ratio = 0.8
    cfg.context.recent_messages_kept = 2
    cfg.context.chars_per_token = 3.5
    return cfg


async def _fake_summarizer(excerpt: str) -> str:
    return "SUMMARY OF EARLIER"


def test_should_not_compact_when_small() -> None:
    cm = ContextManager(_small_config(), _fake_summarizer)
    messages = [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}]
    assert cm.should_compact(messages) is False


@pytest.mark.asyncio
async def test_compaction_preserves_system_and_recent() -> None:
    cm = ContextManager(_small_config(), _fake_summarizer)
    big = "x" * 200
    messages = [{"role": "system", "content": "SYSTEM"}]
    for i in range(8):
        messages.append({"role": "user", "content": f"u{i} {big}"})
        messages.append({"role": "assistant", "content": f"a{i} {big}"})

    last_two = messages[-2:]
    changed = await cm.maybe_compact(messages)

    assert changed == "SUMMARY OF EARLIER"
    assert messages[0] == {"role": "system", "content": "SYSTEM"}
    assert messages[1]["role"] == "system"
    assert "earlier conversation summary" in messages[1]["content"].lower()
    assert "SUMMARY OF EARLIER" in messages[1]["content"]
    # The two most recent messages are preserved verbatim.
    assert messages[-2:] == last_two
    # Net result is shorter than before.
    assert len(messages) == 1 + 1 + 2


@pytest.mark.asyncio
async def test_recent_window_not_started_by_orphan_tool() -> None:
    cm = ContextManager(_small_config(), _fake_summarizer)
    big = "y" * 200
    messages = [{"role": "system", "content": "SYSTEM"}]
    for i in range(6):
        messages.append({"role": "user", "content": f"u{i} {big}"})
        messages.append({"role": "assistant", "content": f"a{i} {big}"})
    # End with an assistant tool call + tool result so the recent boundary could
    # otherwise orphan the tool message.
    messages.append(
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "x", "arguments": "{}"}}],
        }
    )
    messages.append({"role": "tool", "tool_call_id": "c1", "content": "tool result " + big})

    changed = await cm.maybe_compact(messages)
    assert changed is not None
    # No message after the summary may be a tool message without its assistant parent.
    after_summary = messages[2:]
    if after_summary:
        assert after_summary[0]["role"] != "tool"
