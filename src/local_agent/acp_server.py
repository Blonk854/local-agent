"""ACP server: the bridge between Zed and our agent.

This subclass of ``acp.Agent`` implements the lifecycle methods Zed calls over
stdio (JSON-RPC). For this first milestone it streams an echo response so we can
confirm the end-to-end connection inside Zed's agent panel. Later milestones
replace the body of ``prompt`` with the real LLM-driven agent loop.

IMPORTANT: stdout is the JSON-RPC channel. Never ``print`` to stdout from this
process; all diagnostics must go to stderr or a log file.
"""

from __future__ import annotations

import logging
from typing import Any

from acp import (
    PROTOCOL_VERSION,
    Agent,
    InitializeResponse,
    LoadSessionResponse,
    NewSessionResponse,
    PromptResponse,
    start_tool_call,
    text_block,
    tool_content,
    update_agent_message,
    update_agent_thought_text,
    update_tool_call,
)
from acp.interfaces import Client
from acp.schema import (
    AgentCapabilities,
    AudioContentBlock,
    ClientCapabilities,
    EmbeddedResourceContentBlock,
    HttpMcpServer,
    ImageContentBlock,
    Implementation,
    McpServerStdio,
    ResourceContentBlock,
    SseMcpServer,
    TextContentBlock,
)

from pathlib import Path

from .agent import AgentLoop, Conversation, TurnEvents
from .agent.memory import MemoryStore, read_journal
from .config import AgentConfig
from .llm import LLMClient, ToolCall
from .llm.client import LLMConnectionError
from .tools import ToolContext, ToolResult, build_default_registry

log = logging.getLogger("local_agent.acp")


class _ACPTurnEvents(TurnEvents):
    """Bridges agent-loop progress to ACP session updates so Zed renders streamed
    text and live tool-call status."""

    def __init__(self, conn: Client, session_id: str) -> None:
        self._conn = conn
        self._session_id = session_id

    async def on_text(self, delta: str) -> None:
        await self._conn.session_update(
            session_id=self._session_id,
            update=update_agent_message(text_block(delta)),
        )

    async def on_tool_start(self, call: ToolCall) -> None:
        await self._conn.session_update(
            session_id=self._session_id,
            update=start_tool_call(call.id, call.name, status="in_progress"),
        )

    async def on_tool_end(self, call: ToolCall, result: ToolResult) -> None:
        await self._conn.session_update(
            session_id=self._session_id,
            update=update_tool_call(
                call.id,
                status="failed" if result.is_error else "completed",
                content=[tool_content(text_block(result.content))],
            ),
        )

    async def on_notice(self, text: str) -> None:
        await self._conn.session_update(
            session_id=self._session_id,
            update=update_agent_thought_text(text),
        )

PromptBlock = (
    TextContentBlock
    | ImageContentBlock
    | AudioContentBlock
    | ResourceContentBlock
    | EmbeddedResourceContentBlock
)


def _block_text(block: Any) -> str:
    """Extract text from a prompt content block (dict or pydantic model)."""
    if isinstance(block, dict):
        return block.get("text", "")
    return getattr(block, "text", "")


class LocalAgent(Agent):
    """The local research/coding agent exposed to Zed over ACP."""

    _conn: Client

    def __init__(self, config: AgentConfig | None = None) -> None:
        self.config = config or AgentConfig.load()
        self.llm = LLMClient(self.config.llm)
        self.registry = build_default_registry(self.config)
        self.loop = AgentLoop(self.llm, self.config, self.registry)
        self._sessions: dict[str, dict[str, Any]] = {}
        self._conversations: dict[str, Conversation] = {}
        self._stores: dict[str, MemoryStore] = {}

    def _store_for(self, cwd: Path) -> MemoryStore:
        key = str(cwd.resolve())
        store = self._stores.get(key)
        if store is None:
            db_path = cwd / self.config.state_dir / "memory.db"
            store = MemoryStore(db_path)
            self._stores[key] = store
        return store

    def _project_memory(self, store: MemoryStore, cwd: Path) -> str | None:
        parts: list[str] = []
        summary = store.latest_project_summary(str(cwd.resolve()))
        if summary:
            parts.append("Summary of prior work on this project:\n" + summary)
        journal = read_journal(cwd / self.config.state_dir)
        if journal.strip():
            parts.append("Project journal (durable notes):\n" + journal.strip())
        if not parts:
            return None
        preamble = (
            "You have persistent memory of this project from earlier sessions. Use it to "
            "continue seamlessly without asking the user to repeat context."
        )
        return preamble + "\n\n" + "\n\n".join(parts)

    def on_connect(self, conn: Client) -> None:
        self._conn = conn

    async def initialize(
        self,
        protocol_version: int,
        client_capabilities: ClientCapabilities | None = None,
        client_info: Implementation | None = None,
        **kwargs: Any,
    ) -> InitializeResponse:
        log.info("initialize (protocol_version=%s)", protocol_version)
        self._client_capabilities = client_capabilities
        return InitializeResponse(
            protocol_version=PROTOCOL_VERSION,
            agent_capabilities=AgentCapabilities(load_session=True),
            agent_info=Implementation(
                name="local-agent",
                title="Local Agent",
                version="0.1.0",
            ),
        )

    async def new_session(
        self,
        cwd: str,
        additional_directories: list[str] | None = None,
        mcp_servers: list[HttpMcpServer | SseMcpServer | McpServerStdio] | None = None,
        **kwargs: Any,
    ) -> NewSessionResponse:
        session_id = f"session-{len(self._sessions) + 1}"
        self._sessions[session_id] = {"cwd": cwd}

        cwd_path = Path(cwd)
        store = self._store_for(cwd_path)
        store.create_session(session_id, str(cwd_path.resolve()))

        conversation = Conversation()
        conversation.extra_system = self._project_memory(store, cwd_path)
        self._conversations[session_id] = conversation

        log.info("new_session %s (cwd=%s, seeded_memory=%s)", session_id, cwd, bool(conversation.extra_system))
        return NewSessionResponse(session_id=session_id)

    async def load_session(
        self,
        cwd: str,
        session_id: str,
        additional_directories: list[str] | None = None,
        mcp_servers: list[HttpMcpServer | SseMcpServer | McpServerStdio] | None = None,
        **kwargs: Any,
    ) -> LoadSessionResponse | None:
        self._sessions.setdefault(session_id, {"cwd": cwd})

        cwd_path = Path(cwd)
        store = self._store_for(cwd_path)
        store.create_session(session_id, str(cwd_path.resolve()))

        conversation = Conversation()
        conversation.messages = store.load_messages(session_id)
        if not conversation.messages:
            conversation.extra_system = self._project_memory(store, cwd_path)
        self._conversations[session_id] = conversation

        log.info(
            "load_session %s (cwd=%s, restored_messages=%d)",
            session_id,
            cwd,
            len(conversation.messages),
        )
        return LoadSessionResponse()

    async def prompt(
        self,
        prompt: list[PromptBlock],
        session_id: str,
        message_id: str | None = None,
        **kwargs: Any,
    ) -> PromptResponse:
        user_text = "\n".join(_block_text(b) for b in prompt).strip()
        log.info("prompt session=%s chars=%d", session_id, len(user_text))

        conversation = self._conversations.setdefault(session_id, Conversation())
        events = _ACPTurnEvents(self._conn, session_id)
        cwd = Path(self._sessions.get(session_id, {}).get("cwd", "."))
        store = self._store_for(cwd)
        ctx = ToolContext(
            session_id=session_id, cwd=cwd, config=self.config, conn=self._conn, store=store
        )

        try:
            await self.loop.run_turn(conversation, user_text, events, ctx)
        except LLMConnectionError as exc:
            log.error("LLM error: %s", exc)
            await self._conn.session_update(
                session_id=session_id,
                update=update_agent_message(
                    text_block(
                        "I couldn't reach the model in LM Studio. Make sure LM Studio is "
                        f"running with a model loaded and the server is started at "
                        f"{self.config.llm.base_url}.\n\nDetails: {exc}"
                    )
                ),
            )
            return PromptResponse(stop_reason="refusal", user_message_id=message_id)

        return PromptResponse(stop_reason="end_turn", user_message_id=message_id)

    async def cancel(self, session_id: str, **kwargs: Any) -> None:
        log.info("cancel session=%s", session_id)
