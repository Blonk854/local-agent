"""Guardrailed shell command tool.

Commands run in the project working directory with a timeout and an output cap.
A denylist refuses obviously destructive commands. This is a safety guardrail,
not a security sandbox: the command still runs with the agent's own privileges,
so keep the denylist and Zed's permission prompts as your real gate.
"""

from __future__ import annotations

from typing import Any

from .base import Tool, ToolContext, ToolResult
from ._process import run_process


class RunShellTool(Tool):
    name = "run_shell"
    description = (
        "Run a shell command in the project directory and return its combined "
        "stdout/stderr and exit code. Use for builds, tests, git, and file inspection. "
        "Long-running or destructive commands are restricted."
    )
    parameters = {
        "type": "object",
        "properties": {
            "command": {"type": "string", "description": "The shell command to execute."},
        },
        "required": ["command"],
    }

    async def run(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        cfg = ctx.config.tools.shell
        if not cfg.enabled:
            return ToolResult.error("The shell tool is disabled in this agent's configuration.")

        command = args["command"].strip()
        if not command:
            return ToolResult.error("No command provided.")

        lowered = command.lower()
        for pattern in cfg.denied_patterns:
            if pattern.lower() in lowered:
                return ToolResult.error(
                    f"Refused: the command matches a blocked pattern ('{pattern}'). "
                    "This command is not allowed for safety."
                )

        result = await run_process(
            cmd=command,
            cwd=ctx.cwd,
            timeout=cfg.timeout,
            max_output_chars=cfg.max_output_chars,
            use_shell=True,
        )

        if result.timed_out:
            return ToolResult.error(
                f"Command timed out after {cfg.timeout:.0f}s and was terminated.\n\n"
                f"Partial output:\n{result.output}"
            )

        header = f"(exit code {result.exit_code})\n"
        body = result.output if result.output.strip() else "(no output)"
        return ToolResult(content=header + body, is_error=bool(result.exit_code))
