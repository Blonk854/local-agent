"""Tests for the shell and code-execution tools."""

from __future__ import annotations

from pathlib import Path

import pytest

from local_agent.config import AgentConfig
from local_agent.tools import ToolContext
from local_agent.tools.code_exec import RunPythonTool
from local_agent.tools.shell import RunShellTool


def _ctx(tmp_path: Path) -> ToolContext:
    return ToolContext(session_id="t", cwd=tmp_path, config=AgentConfig(), conn=None)


@pytest.mark.asyncio
async def test_run_python_prints_output(tmp_path: Path) -> None:
    ctx = _ctx(tmp_path)
    res = await RunPythonTool().run({"code": "print(6 * 7)"}, ctx)
    assert not res.is_error
    assert "42" in res.content


@pytest.mark.asyncio
async def test_run_python_nonzero_exit_marks_error(tmp_path: Path) -> None:
    ctx = _ctx(tmp_path)
    res = await RunPythonTool().run({"code": "import sys; sys.exit(3)"}, ctx)
    assert res.is_error


@pytest.mark.asyncio
async def test_run_python_timeout(tmp_path: Path) -> None:
    ctx = _ctx(tmp_path)
    ctx.config.tools.code_exec.timeout = 1.0
    res = await RunPythonTool().run({"code": "import time; time.sleep(10)"}, ctx)
    assert res.is_error
    assert "timed out" in res.content.lower()


@pytest.mark.asyncio
async def test_shell_denylist_blocks(tmp_path: Path) -> None:
    ctx = _ctx(tmp_path)
    res = await RunShellTool().run({"command": "rm -rf /"}, ctx)
    assert res.is_error
    assert "blocked pattern" in res.content.lower()


@pytest.mark.asyncio
async def test_shell_runs_in_project_cwd(tmp_path: Path) -> None:
    (tmp_path / "marker.txt").write_text("x", encoding="utf-8")
    ctx = _ctx(tmp_path)
    # `dir` on Windows, `ls` elsewhere; use python for portability instead.
    import sys

    res = await RunShellTool().run(
        {"command": f'"{sys.executable}" -c "import os; print(os.listdir())"'}, ctx
    )
    assert not res.is_error
    assert "marker.txt" in res.content


@pytest.mark.asyncio
async def test_shell_disabled(tmp_path: Path) -> None:
    ctx = _ctx(tmp_path)
    ctx.config.tools.shell.enabled = False
    res = await RunShellTool().run({"command": "echo hi"}, ctx)
    assert res.is_error
    assert "disabled" in res.content.lower()
