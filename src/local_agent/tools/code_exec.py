"""Sandboxed-ish Python code execution tool.

Runs a snippet in a fresh subprocess using the agent's Python interpreter, with
the project directory as the working directory, a timeout, and an output cap.

Important: this is process isolation with limits, not a true security sandbox.
The code runs with the agent's privileges and can access the network and the
project files. Treat it like running a script yourself, and rely on Zed's
permission prompt before it executes.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path
from typing import Any

from .base import Tool, ToolContext, ToolResult
from ._process import run_process


class RunPythonTool(Tool):
    name = "run_python"
    description = (
        "Execute a Python 3 snippet for analysis or computation and return its "
        "stdout/stderr. The working directory is the project root. Print results "
        "you want to see; the return value is not captured."
    )
    parameters = {
        "type": "object",
        "properties": {
            "code": {"type": "string", "description": "Python source code to execute."},
        },
        "required": ["code"],
    }

    async def run(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        cfg = ctx.config.tools.code_exec
        if not cfg.enabled:
            return ToolResult.error("The code execution tool is disabled in this agent's configuration.")

        code = args["code"]
        with tempfile.TemporaryDirectory() as tmp:
            script = Path(tmp) / "snippet.py"
            script.write_text(code, encoding="utf-8")

            result = await run_process(
                cmd=[sys.executable, "-I", str(script)],
                cwd=ctx.cwd,
                timeout=cfg.timeout,
                max_output_chars=cfg.max_output_chars,
                use_shell=False,
            )

        if result.timed_out:
            return ToolResult.error(
                f"Code timed out after {cfg.timeout:.0f}s and was terminated.\n\n"
                f"Partial output:\n{result.output}"
            )

        body = result.output if result.output.strip() else "(no output)"
        return ToolResult(content=body, is_error=bool(result.exit_code))
