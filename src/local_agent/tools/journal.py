"""Journal tools: durable, human-readable project notes.

The journal (``<state_dir>/JOURNAL.md``) survives across sessions and is injected
into new sessions, so the agent can leave itself notes about decisions, progress,
and next steps -- the antidote to losing the thread when starting a new chat.
"""

from __future__ import annotations

from typing import Any

from ..agent.memory import append_journal, read_journal
from .base import Tool, ToolContext, ToolResult


def _state_dir(ctx: ToolContext):
    return ctx.cwd / ctx.config.state_dir


class AppendJournalTool(Tool):
    name = "append_to_journal"
    description = (
        "Append a dated note to the project journal for durable, cross-session memory. "
        "Record decisions made, important findings, the current state of the work, and "
        "the next steps so a future session can pick up where this one left off."
    )
    parameters = {
        "type": "object",
        "properties": {
            "note": {"type": "string", "description": "The note to record (markdown allowed)."},
        },
        "required": ["note"],
    }

    async def run(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        note = args["note"].strip()
        if not note:
            return ToolResult.error("Refusing to write an empty journal note.")
        append_journal(_state_dir(ctx), note)
        return ToolResult(content="Saved a note to the project journal.")


class ReadJournalTool(Tool):
    name = "read_journal"
    description = "Read the full project journal of durable notes from previous and current sessions."
    parameters = {"type": "object", "properties": {}}

    async def run(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        text = read_journal(_state_dir(ctx))
        if not text.strip():
            return ToolResult(content="The project journal is empty.")
        return ToolResult(content=text)


def journal_tools() -> list[Tool]:
    return [AppendJournalTool(), ReadJournalTool()]
