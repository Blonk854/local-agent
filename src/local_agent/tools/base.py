"""Base classes for agent tools.

A ``Tool`` declares an OpenAI-style JSON schema for its parameters and an async
``run`` method. The ``ToolRegistry`` exposes the tools to the LLM in the format
LM Studio expects and dispatches calls by name.

``ToolContext`` carries everything a tool needs at run time -- the ACP client
connection (so file tools can render diffs in Zed), the session id, the project
working directory, and the agent config.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..config import AgentConfig


class ToolError(Exception):
    """Raised by a tool to signal a recoverable error fed back to the model."""


@dataclass
class ToolContext:
    session_id: str
    cwd: Path
    config: AgentConfig
    # The ACP client connection (acp.interfaces.Client). Optional so tools can be
    # unit-tested without a live ACP session.
    conn: Any | None = None
    # The per-project MemoryStore (agent.memory.MemoryStore). Optional; typed as
    # Any to avoid a tools <-> agent import cycle.
    store: Any | None = None


@dataclass
class ToolResult:
    content: str
    is_error: bool = False

    @classmethod
    def error(cls, message: str) -> "ToolResult":
        return cls(content=message, is_error=True)


class Tool(ABC):
    """A capability the agent can invoke.

    Subclasses set ``name``, ``description``, and ``parameters`` (a JSON Schema
    object describing the arguments) and implement ``run``.
    """

    name: str = ""
    description: str = ""
    parameters: dict[str, Any] = {"type": "object", "properties": {}}

    @abstractmethod
    async def run(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        raise NotImplementedError

    def to_openai_schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


class ToolRegistry:
    def __init__(self, tools: list[Tool] | None = None) -> None:
        self._tools: dict[str, Tool] = {}
        for tool in tools or []:
            self.register(tool)

    def register(self, tool: Tool) -> None:
        if not tool.name:
            raise ValueError("Tool must define a non-empty name")
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def names(self) -> list[str]:
        return list(self._tools)

    def __len__(self) -> int:
        return len(self._tools)

    def openai_tools(self) -> list[dict[str, Any]]:
        return [tool.to_openai_schema() for tool in self._tools.values()]
