"""End-to-end smoke test: spawn the agent over stdio like Zed does and confirm
the initialize -> new_session -> prompt round-trip streams a response back."""

from __future__ import annotations

import sys
from typing import Any
from uuid import uuid4

import pytest
from acp import PROTOCOL_VERSION, spawn_agent_process, text_block
from acp.interfaces import Client


class _CollectingClient(Client):
    def __init__(self) -> None:
        self.updates: list[Any] = []

    async def request_permission(self, options, session_id, tool_call, **kwargs: Any):
        return {"outcome": {"outcome": "cancelled"}}

    async def session_update(self, session_id, update, **kwargs: Any):
        self.updates.append(update)


@pytest.mark.asyncio
async def test_prompt_round_trip() -> None:
    client = _CollectingClient()
    async with spawn_agent_process(
        client, sys.executable, "-m", "local_agent", "--acp"
    ) as (conn, _proc):
        init = await conn.initialize(protocol_version=PROTOCOL_VERSION)
        assert init.protocol_version == PROTOCOL_VERSION

        session = await conn.new_session(cwd=".", mcp_servers=[])
        assert session.session_id

        await conn.prompt(
            session_id=session.session_id,
            prompt=[text_block("hello agent")],
            message_id=str(uuid4()),
        )

    assert client.updates, "expected at least one streamed session update"
