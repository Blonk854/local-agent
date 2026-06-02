"""The core agent loop.

A user turn runs as an iterative cycle:

  1. Send the conversation (plus tool schemas) to the model.
  2. If the model requests tool calls, execute them, append their results, and
     loop again so the model can use the results.
  3. Otherwise, the assistant's text is the final answer.

Tool calls are normalized through ``llm.tool_calls`` so models that emit
malformed JSON or print calls into their content still work. The loop reports
progress through a ``TurnEvents`` object so the ACP layer can render streaming
text and tool-call status in Zed without the loop knowing about ACP.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..config import AgentConfig
from ..llm import LLMClient, ToolCall
from ..llm.tool_calls import extract_fallback_tool_calls, validate_arguments
from ..tools import ToolContext, ToolError, ToolRegistry, ToolResult
from .context import ContextManager, build_summary_messages

log = logging.getLogger("local_agent.loop")

DEFAULT_SYSTEM_PROMPT = (
    "You are Local Agent, a careful research and coding assistant running locally "
    "via LM Studio inside the Zed editor. You help with long-running research and "
    "coding projects. Be concise and precise. When you are unsure, say so rather "
    "than guessing.\n\n"
    "You may call the provided tools to read or change files, run commands, and "
    "gather information. Call a tool by returning a proper tool call; do not "
    "describe the call in prose. After receiving tool results, continue until the "
    "task is done, then give a short final summary."
)


@dataclass
class Conversation:
    """In-memory conversation state for a single session."""

    messages: list[dict[str, Any]] = field(default_factory=list)
    # Per-session context (e.g. project memory) appended to the system prompt.
    extra_system: str | None = None

    def ensure_system(self, system_prompt: str) -> None:
        if not self.messages or self.messages[0].get("role") != "system":
            content = system_prompt
            if self.extra_system:
                content = f"{system_prompt}\n\n{self.extra_system}"
            self.messages.insert(0, {"role": "system", "content": content})

    def add_user(self, text: str) -> dict[str, Any]:
        msg = {"role": "user", "content": text}
        self.messages.append(msg)
        return msg

    def add_assistant(self, text: str) -> dict[str, Any]:
        msg = {"role": "assistant", "content": text}
        self.messages.append(msg)
        return msg


class TurnEvents:
    """Hooks the ACP layer overrides to surface progress. Defaults are no-ops."""

    async def on_text(self, delta: str) -> None:
        ...

    async def on_tool_start(self, call: ToolCall) -> None:
        ...

    async def on_tool_end(self, call: ToolCall, result: ToolResult) -> None:
        ...

    async def on_notice(self, text: str) -> None:
        """A non-answer status note (e.g. context was compacted)."""
        ...


class AgentLoop:
    def __init__(
        self,
        llm: LLMClient,
        config: AgentConfig,
        registry: ToolRegistry | None = None,
    ) -> None:
        self.llm = llm
        self.config = config
        self.registry = registry or ToolRegistry()
        self.system_prompt = DEFAULT_SYSTEM_PROMPT
        self.context = ContextManager(config, self._summarize)

    async def _summarize(self, excerpt: str) -> str:
        result = await self.llm.stream_chat(build_summary_messages(excerpt))
        return result.content

    async def run_turn(
        self,
        conversation: Conversation,
        user_text: str,
        events: TurnEvents | None = None,
        ctx: ToolContext | None = None,
    ) -> str:
        events = events or TurnEvents()
        ctx = ctx or ToolContext(session_id="local", cwd=Path.cwd(), config=self.config)

        conversation.ensure_system(self.system_prompt)
        self._persist(ctx, conversation.add_user(user_text))

        tools_schema = self.registry.openai_tools() or None
        known_names = set(self.registry.names())
        last_text = ""

        for iteration in range(self.config.max_iterations):
            summary = await self.context.maybe_compact(conversation.messages)
            if summary is not None:
                self._save_summary(ctx, summary)
                await events.on_notice(
                    "Summarized earlier conversation to stay within the model's context window."
                )

            result = await self.llm.stream_chat(
                conversation.messages,
                tools=tools_schema,
                on_delta=events.on_text,
            )
            last_text = result.content

            calls = result.tool_calls
            native = bool(calls)
            if not calls and known_names:
                calls = extract_fallback_tool_calls(result.content, known_names)

            if not calls:
                self._persist(ctx, conversation.add_assistant(result.content))
                return result.content

            log.info("iteration %d: %d tool call(s)", iteration, len(calls))
            self._record_assistant_tool_turn(conversation, result.content, calls, native, ctx)

            for call in calls:
                await events.on_tool_start(call)
                tool_result = await self._dispatch(call, ctx)
                await events.on_tool_end(call, tool_result)
                self._record_tool_result(conversation, call, tool_result, native, ctx)

        # Hit the iteration ceiling; ask the model for a final answer with no tools.
        result = await self.llm.stream_chat(conversation.messages, on_delta=events.on_text)
        self._persist(ctx, conversation.add_assistant(result.content or last_text))
        return result.content or last_text

    def _persist(self, ctx: ToolContext, message: dict[str, Any]) -> None:
        store = getattr(ctx, "store", None)
        if store is None:
            return
        try:
            store.append_message(ctx.session_id, message)
        except Exception as exc:  # noqa: BLE001 - persistence must never break a turn
            log.warning("failed to persist message: %s", exc)

    def _save_summary(self, ctx: ToolContext, summary: str) -> None:
        store = getattr(ctx, "store", None)
        if store is None:
            return
        try:
            store.save_summary(ctx.session_id, summary)
        except Exception as exc:  # noqa: BLE001
            log.warning("failed to persist summary: %s", exc)

    async def _dispatch(self, call: ToolCall, ctx: ToolContext) -> ToolResult:
        tool = self.registry.get(call.name)
        if tool is None:
            return ToolResult.error(
                f"Unknown tool '{call.name}'. Available tools: {', '.join(self.registry.names())}"
            )

        args = call.parsed_arguments()
        schema_error = validate_arguments(tool.parameters, args)
        if schema_error:
            return ToolResult.error(f"{schema_error}\nPlease call '{call.name}' again with corrected arguments.")

        try:
            return await tool.run(args, ctx)
        except ToolError as exc:
            return ToolResult.error(str(exc))
        except Exception as exc:  # noqa: BLE001 - surface any tool failure to the model
            log.exception("tool %s crashed", call.name)
            return ToolResult.error(f"Tool '{call.name}' failed: {exc}")

    def _record_assistant_tool_turn(
        self,
        conversation: Conversation,
        content: str,
        calls: list[ToolCall],
        native: bool,
        ctx: ToolContext,
    ) -> None:
        if native:
            msg = {
                "role": "assistant",
                "content": content or None,
                "tool_calls": [
                    {
                        "id": call.id,
                        "type": "function",
                        "function": {"name": call.name, "arguments": call.arguments},
                    }
                    for call in calls
                ],
            }
        else:
            # Fallback path: keep the model's own text so the transcript stays coherent.
            msg = {"role": "assistant", "content": content}
        conversation.messages.append(msg)
        self._persist(ctx, msg)

    def _record_tool_result(
        self,
        conversation: Conversation,
        call: ToolCall,
        result: ToolResult,
        native: bool,
        ctx: ToolContext,
    ) -> None:
        body = result.content if not result.is_error else f"ERROR: {result.content}"
        if native:
            msg = {"role": "tool", "tool_call_id": call.id, "content": body}
        else:
            # Models that emitted text-based calls usually don't accept the tool
            # role, so feed the result back as a user message.
            msg = {"role": "user", "content": f"[tool:{call.name}] result:\n{body}"}
        conversation.messages.append(msg)
        self._persist(ctx, msg)
