"""Context management: token budgeting and automatic compaction.

Long research sessions overflow a local model's context window. Rather than
hard-failing (or silently dropping messages and losing the thread), this keeps
the running prompt within budget by summarizing older turns into a compact
"earlier conversation summary" while preserving the system prompt and the most
recent messages verbatim.

Token counts are estimated (chars / chars_per_token plus per-message overhead),
which is accurate enough to decide *when* to compact without depending on a
model-specific tokenizer.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Awaitable, Callable

from ..config import AgentConfig

log = logging.getLogger("local_agent.context")

# Async function that turns excerpt text into a concise summary.
Summarizer = Callable[[str], Awaitable[str]]

_PER_MESSAGE_OVERHEAD_TOKENS = 4
_SUMMARY_MARKER = "[earlier conversation summary]"


class ContextManager:
    def __init__(self, config: AgentConfig, summarizer: Summarizer) -> None:
        self.config = config
        self.summarizer = summarizer

    @property
    def budget(self) -> int:
        return max(
            512,
            self.config.llm.context_window - self.config.context.response_reserve_tokens,
        )

    def estimate_message_tokens(self, message: dict[str, Any]) -> int:
        chars = 0
        content = message.get("content")
        if isinstance(content, str):
            chars += len(content)
        for call in message.get("tool_calls") or []:
            fn = call.get("function", {})
            chars += len(fn.get("name", "")) + len(fn.get("arguments", ""))
        return int(chars / self.config.context.chars_per_token) + _PER_MESSAGE_OVERHEAD_TOKENS

    def estimate_tokens(self, messages: list[dict[str, Any]]) -> int:
        return sum(self.estimate_message_tokens(m) for m in messages)

    def should_compact(self, messages: list[dict[str, Any]]) -> bool:
        return self.estimate_tokens(messages) > self.budget * self.config.context.trigger_ratio

    async def maybe_compact(self, messages: list[dict[str, Any]]) -> str | None:
        """Compact ``messages`` in place if over budget.

        Returns the summary text if compaction happened, otherwise ``None``.
        """
        if not self.should_compact(messages):
            return None

        has_system = bool(messages) and messages[0].get("role") == "system"
        system = messages[0] if has_system else None
        body = messages[1:] if has_system else list(messages)

        keep = self.config.context.recent_messages_kept
        if len(body) <= keep:
            # Not enough older history to compact safely.
            return None

        recent = body[-keep:]
        older = body[: len(body) - keep]

        # Don't let the recent window start on an orphaned tool result (a tool
        # message with no preceding assistant tool_calls breaks the API).
        while recent and recent[0].get("role") == "tool":
            older.append(recent.pop(0))

        if not older or not recent:
            return None

        excerpt = _render_messages(older)
        try:
            summary = await self.summarizer(excerpt)
        except Exception as exc:  # noqa: BLE001 - never let compaction crash a turn
            log.warning("compaction summarizer failed: %s", exc)
            return None

        summary = summary.strip()
        summary_message = {
            "role": "system",
            "content": f"{_SUMMARY_MARKER}\n{summary}",
        }

        new_messages = ([system] if system else []) + [summary_message] + recent
        messages[:] = new_messages
        log.info("compacted %d older messages into a summary", len(older))
        return summary


def _render_messages(messages: list[dict[str, Any]]) -> str:
    lines: list[str] = []
    for msg in messages:
        role = msg.get("role", "?")
        content = msg.get("content")
        if content:
            lines.append(f"{role.upper()}: {content}")
        for call in msg.get("tool_calls") or []:
            fn = call.get("function", {})
            lines.append(f"{role.upper()} called tool {fn.get('name')}({fn.get('arguments', '')})")
    return "\n".join(lines)


SUMMARY_SYSTEM_PROMPT = (
    "You compress conversation history for an AI coding/research agent. Produce a "
    "concise but information-dense summary of the excerpt below. Preserve: key "
    "decisions, established facts, file paths and changes made, tool results that "
    "matter, and any open tasks or next steps. Use short bullet points. Do not "
    "invent details."
)


def build_summary_messages(excerpt: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SUMMARY_SYSTEM_PROMPT},
        {"role": "user", "content": f"Excerpt to summarize:\n\n{excerpt}"},
    ]
