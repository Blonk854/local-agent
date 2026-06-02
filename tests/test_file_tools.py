"""Tests for the file tools using local fallback (no ACP client)."""

from __future__ import annotations

from pathlib import Path

import pytest

from local_agent.config import AgentConfig
from local_agent.tools import ToolContext, ToolError
from local_agent.tools.files import (
    EditFileTool,
    ListDirectoryTool,
    ReadFileTool,
    WriteFileTool,
)


def _ctx(tmp_path: Path) -> ToolContext:
    return ToolContext(session_id="t", cwd=tmp_path, config=AgentConfig(), conn=None)


@pytest.mark.asyncio
async def test_write_then_read(tmp_path: Path) -> None:
    ctx = _ctx(tmp_path)
    res = await WriteFileTool().run({"path": "notes/todo.txt", "content": "line1\nline2\n"}, ctx)
    assert not res.is_error
    assert (tmp_path / "notes" / "todo.txt").read_text(encoding="utf-8") == "line1\nline2\n"

    read = await ReadFileTool().run({"path": "notes/todo.txt"}, ctx)
    assert read.content == "line1\nline2\n"


@pytest.mark.asyncio
async def test_read_with_line_range(tmp_path: Path) -> None:
    (tmp_path / "f.txt").write_text("a\nb\nc\nd\n", encoding="utf-8")
    ctx = _ctx(tmp_path)
    res = await ReadFileTool().run({"path": "f.txt", "start_line": 2, "limit": 2}, ctx)
    assert res.content == "b\nc"


@pytest.mark.asyncio
async def test_edit_unique(tmp_path: Path) -> None:
    (tmp_path / "f.txt").write_text("hello world", encoding="utf-8")
    ctx = _ctx(tmp_path)
    res = await EditFileTool().run(
        {"path": "f.txt", "old_string": "world", "new_string": "there"}, ctx
    )
    assert not res.is_error
    assert (tmp_path / "f.txt").read_text(encoding="utf-8") == "hello there"


@pytest.mark.asyncio
async def test_edit_ambiguous_raises(tmp_path: Path) -> None:
    (tmp_path / "f.txt").write_text("x x x", encoding="utf-8")
    ctx = _ctx(tmp_path)
    with pytest.raises(ToolError):
        await EditFileTool().run({"path": "f.txt", "old_string": "x", "new_string": "y"}, ctx)


@pytest.mark.asyncio
async def test_edit_replace_all(tmp_path: Path) -> None:
    (tmp_path / "f.txt").write_text("x x x", encoding="utf-8")
    ctx = _ctx(tmp_path)
    res = await EditFileTool().run(
        {"path": "f.txt", "old_string": "x", "new_string": "y", "replace_all": True}, ctx
    )
    assert "3" in res.content
    assert (tmp_path / "f.txt").read_text(encoding="utf-8") == "y y y"


@pytest.mark.asyncio
async def test_list_directory(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text("", encoding="utf-8")
    (tmp_path / "sub").mkdir()
    ctx = _ctx(tmp_path)
    res = await ListDirectoryTool().run({"path": "."}, ctx)
    assert "sub/" in res.content
    assert "a.txt" in res.content


@pytest.mark.asyncio
async def test_path_escape_blocked(tmp_path: Path) -> None:
    ctx = _ctx(tmp_path)
    with pytest.raises(ToolError):
        await ReadFileTool().run({"path": "../../etc/passwd"}, ctx)
