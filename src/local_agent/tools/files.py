"""File tools.

When an ACP client (Zed) is connected, reads and writes go through the client's
filesystem methods so edits respect the in-editor buffer and render as diffs.
Without a client (tests, headless), they fall back to direct local I/O.

All paths are resolved against the project root and are not allowed to escape it.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from .base import Tool, ToolContext, ToolError, ToolResult

log = logging.getLogger("local_agent.tools.files")

MAX_READ_CHARS = 200_000


def _resolve(ctx: ToolContext, path_str: str) -> Path:
    root = ctx.cwd.resolve()
    raw = Path(path_str)
    candidate = (raw if raw.is_absolute() else root / raw).resolve()
    try:
        candidate.relative_to(root)
    except ValueError as exc:
        raise ToolError(
            f"Path '{path_str}' is outside the project directory and is not allowed."
        ) from exc
    return candidate


async def _read_text(ctx: ToolContext, path: Path) -> str:
    if ctx.conn is not None:
        try:
            resp = await ctx.conn.read_text_file(path=str(path), session_id=ctx.session_id)
            return resp.content
        except Exception as exc:  # noqa: BLE001 - fall back to local read
            log.debug("ACP read_text_file failed (%s); using local read", exc)
    if not path.exists():
        raise ToolError(f"File not found: {path}")
    return path.read_text(encoding="utf-8", errors="replace")


async def _write_text(ctx: ToolContext, path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if ctx.conn is not None:
        try:
            await ctx.conn.write_text_file(
                content=content, path=str(path), session_id=ctx.session_id
            )
            return
        except Exception as exc:  # noqa: BLE001 - fall back to local write
            log.debug("ACP write_text_file failed (%s); using local write", exc)
    path.write_text(content, encoding="utf-8")


class ReadFileTool(Tool):
    name = "read_file"
    description = (
        "Read a UTF-8 text file from the project. Optionally start at a line and "
        "limit the number of lines returned."
    )
    parameters = {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Path relative to the project root."},
            "start_line": {"type": "integer", "minimum": 1, "description": "1-based first line to return."},
            "limit": {"type": "integer", "minimum": 1, "description": "Maximum number of lines to return."},
        },
        "required": ["path"],
    }

    async def run(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        path = _resolve(ctx, args["path"])
        text = await _read_text(ctx, path)

        start_line = args.get("start_line")
        limit = args.get("limit")
        if start_line or limit:
            lines = text.splitlines()
            begin = (start_line - 1) if start_line else 0
            end = (begin + limit) if limit else len(lines)
            text = "\n".join(lines[begin:end])

        truncated = False
        if len(text) > MAX_READ_CHARS:
            text = text[:MAX_READ_CHARS]
            truncated = True

        suffix = "\n\n[...truncated]" if truncated else ""
        return ToolResult(content=text + suffix)


class WriteFileTool(Tool):
    name = "write_file"
    description = (
        "Create a new file or overwrite an existing one with the given content. "
        "Parent directories are created as needed."
    )
    parameters = {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Path relative to the project root."},
            "content": {"type": "string", "description": "Full file content to write."},
        },
        "required": ["path", "content"],
    }

    async def run(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        path = _resolve(ctx, args["path"])
        content = args["content"]
        await _write_text(ctx, path, content)
        return ToolResult(content=f"Wrote {len(content)} characters to {path.name}.")


class EditFileTool(Tool):
    name = "edit_file"
    description = (
        "Replace an exact substring in a file. By default the old text must appear "
        "exactly once; set replace_all to replace every occurrence."
    )
    parameters = {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Path relative to the project root."},
            "old_string": {"type": "string", "description": "Exact text to replace."},
            "new_string": {"type": "string", "description": "Replacement text."},
            "replace_all": {"type": "boolean", "description": "Replace all occurrences (default false)."},
        },
        "required": ["path", "old_string", "new_string"],
    }

    async def run(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        path = _resolve(ctx, args["path"])
        old = args["old_string"]
        new = args["new_string"]
        replace_all = bool(args.get("replace_all", False))

        text = await _read_text(ctx, path)
        count = text.count(old)
        if count == 0:
            raise ToolError("old_string was not found in the file. Read the file and try again with exact text.")
        if count > 1 and not replace_all:
            raise ToolError(
                f"old_string appears {count} times. Provide more surrounding context to make it unique, "
                "or set replace_all=true."
            )

        updated = text.replace(old, new) if replace_all else text.replace(old, new, 1)
        await _write_text(ctx, path, updated)
        replaced = count if replace_all else 1
        return ToolResult(content=f"Replaced {replaced} occurrence(s) in {path.name}.")


class ListDirectoryTool(Tool):
    name = "list_directory"
    description = "List files and subdirectories in a directory within the project."
    parameters = {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Directory path relative to the project root (default '.')."},
        },
    }

    async def run(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        path = _resolve(ctx, args.get("path", "."))
        if not path.exists():
            raise ToolError(f"Directory not found: {path}")
        if not path.is_dir():
            raise ToolError(f"Not a directory: {path}")

        entries = sorted(path.iterdir(), key=lambda p: (p.is_file(), p.name.lower()))
        lines = [f"{e.name}/" if e.is_dir() else e.name for e in entries]
        listing = "\n".join(lines) if lines else "(empty directory)"
        return ToolResult(content=listing)


def file_tools() -> list[Tool]:
    return [ReadFileTool(), WriteFileTool(), EditFileTool(), ListDirectoryTool()]
