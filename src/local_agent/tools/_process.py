"""Shared helper for running subprocesses with a timeout and output cap."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from pathlib import Path


@dataclass
class ProcessResult:
    exit_code: int | None
    output: str
    timed_out: bool


async def run_process(
    *,
    cmd: str | list[str],
    cwd: Path,
    timeout: float,
    max_output_chars: int,
    use_shell: bool,
) -> ProcessResult:
    """Run a command, capturing combined stdout/stderr.

    On timeout the process tree is terminated and ``timed_out`` is set.
    """
    if use_shell:
        assert isinstance(cmd, str)
        proc = await asyncio.create_subprocess_shell(
            cmd,
            cwd=str(cwd),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
        )
    else:
        assert isinstance(cmd, list)
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            cwd=str(cwd),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
        )

    timed_out = False
    try:
        stdout, _ = await asyncio.wait_for(proc.communicate(), timeout=timeout)
    except asyncio.TimeoutError:
        timed_out = True
        try:
            proc.kill()
        except ProcessLookupError:
            pass
        try:
            stdout, _ = await asyncio.wait_for(proc.communicate(), timeout=5)
        except (asyncio.TimeoutError, ProcessLookupError):
            stdout = b""

    text = (stdout or b"").decode("utf-8", errors="replace")
    if len(text) > max_output_chars:
        text = text[:max_output_chars] + "\n[...output truncated]"

    return ProcessResult(exit_code=proc.returncode, output=text, timed_out=timed_out)
