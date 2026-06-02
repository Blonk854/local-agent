"""Builds the set of tools available to the agent.

As later milestones add shell, code execution, RAG, and web tools, register them
here (gated by config where appropriate).
"""

from __future__ import annotations

import logging

from ..config import AgentConfig
from .base import ToolRegistry
from .code_exec import RunPythonTool
from .files import file_tools
from .journal import journal_tools
from .shell import RunShellTool

log = logging.getLogger("local_agent.tools")


def build_default_registry(config: AgentConfig) -> ToolRegistry:
    registry = ToolRegistry()
    for tool in file_tools():
        registry.register(tool)
    if config.tools.shell.enabled:
        registry.register(RunShellTool())
    if config.tools.code_exec.enabled:
        registry.register(RunPythonTool())
    for tool in journal_tools():
        registry.register(tool)
    if config.tools.rag.enabled:
        try:
            from .rag import rag_tools

            for tool in rag_tools(config):
                registry.register(tool)
        except ImportError as exc:
            log.warning("RAG tools unavailable (install the 'rag' extra): %s", exc)
    if config.tools.web.enabled:
        try:
            from .web import web_tools

            for tool in web_tools(config.tools.web):
                registry.register(tool)
        except ImportError as exc:
            log.warning("Web tools unavailable (install the 'web' extra): %s", exc)
    return registry
