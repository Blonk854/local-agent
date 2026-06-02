"""Configuration loading for the local agent.

Settings are resolved with the following precedence (highest first):
1. Environment variables
2. A YAML config file (``config.yaml`` in the project root, or ``LOCAL_AGENT_CONFIG``)
3. Built-in defaults

Keeping this in one place makes it easy to point the agent at a different
LM Studio endpoint or model without touching code.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


def _env(name: str, default: str | None = None) -> str | None:
    value = os.environ.get(name)
    return value if value is not None and value != "" else default


@dataclass
class LLMConfig:
    """How to reach the LM Studio (OpenAI-compatible) server."""

    base_url: str = "http://localhost:1234/v1"
    api_key: str = "lm-studio"  # LM Studio ignores this, but the OpenAI SDK requires a value.
    model: str = "qwen2.5-vl-7b-instruct"
    embedding_model: str = "text-embedding-nomic-embed-text-v1.5"
    temperature: float = 0.2
    # Approximate context window of the loaded model (tokens). Used by the
    # context manager to decide when to compact. Override per model.
    context_window: int = 8192
    request_timeout: float = 300.0


DEFAULT_DENIED_SHELL_PATTERNS = [
    "rm -rf",
    "rm -fr",
    "rmdir /s",
    "del /f",
    "del /q",
    "format ",
    "mkfs",
    "dd if=",
    ":(){",
    "shutdown",
    "reboot",
    "reg delete",
    "diskpart",
    "> /dev/sd",
]


@dataclass
class ShellToolConfig:
    enabled: bool = True
    timeout: float = 60.0
    max_output_chars: int = 20_000
    # Commands containing any of these (case-insensitive) substrings are refused.
    denied_patterns: list[str] = field(
        default_factory=lambda: list(DEFAULT_DENIED_SHELL_PATTERNS)
    )


@dataclass
class CodeExecToolConfig:
    enabled: bool = True
    timeout: float = 60.0
    max_output_chars: int = 20_000


@dataclass
class RagToolConfig:
    enabled: bool = True
    chunk_size: int = 1000  # characters per chunk
    chunk_overlap: int = 200
    top_k: int = 5
    # File extensions to ingest when given a directory.
    include_extensions: list[str] = field(
        default_factory=lambda: [".txt", ".md", ".markdown", ".py", ".rst", ".json", ".pdf"]
    )


@dataclass
class WebToolConfig:
    enabled: bool = True
    search_enabled: bool = True
    timeout: float = 20.0
    max_content_chars: int = 20_000
    max_results: int = 5
    # Domain access policy for fetching: "ask" (permission prompt per new domain),
    # "denylist" (allow all except blocked), or "allowlist" (only listed domains).
    domain_policy: str = "ask"
    allowlist: list[str] = field(default_factory=list)
    denylist: list[str] = field(default_factory=list)
    # SSRF guard: block requests that resolve to private/loopback/link-local IPs.
    block_private_addresses: bool = True
    user_agent: str = "LocalAgent/0.1 (local research assistant)"
    max_redirects: int = 5


@dataclass
class ToolsConfig:
    shell: ShellToolConfig = field(default_factory=ShellToolConfig)
    code_exec: CodeExecToolConfig = field(default_factory=CodeExecToolConfig)
    rag: RagToolConfig = field(default_factory=RagToolConfig)
    web: WebToolConfig = field(default_factory=WebToolConfig)


@dataclass
class ContextConfig:
    """Controls token budgeting and automatic compaction."""

    # Tokens reserved for the model's response (kept free in the budget).
    response_reserve_tokens: int = 1024
    # Compact once estimated prompt tokens exceed this fraction of the budget.
    trigger_ratio: float = 0.8
    # How many of the most recent messages to keep verbatim when compacting.
    recent_messages_kept: int = 10
    # Rough characters-per-token estimate used when no tokenizer is available.
    chars_per_token: float = 3.5


@dataclass
class AgentConfig:
    """Top-level agent configuration."""

    llm: LLMConfig = field(default_factory=LLMConfig)
    tools: ToolsConfig = field(default_factory=ToolsConfig)
    context: ContextConfig = field(default_factory=ContextConfig)
    # Max agent loop iterations (tool calls) per user turn before forcing a stop.
    max_iterations: int = 25
    # Directory (relative to project root) for per-project memory and indexes.
    state_dir: str = ".local_agent"

    @classmethod
    def load(cls, project_root: Path | None = None) -> "AgentConfig":
        project_root = project_root or Path.cwd()
        data: dict[str, Any] = {}

        config_path = _env("LOCAL_AGENT_CONFIG")
        candidate = Path(config_path) if config_path else project_root / "config.yaml"
        if candidate.is_file():
            with candidate.open("r", encoding="utf-8") as fh:
                data = yaml.safe_load(fh) or {}

        llm_data = dict(data.get("llm", {}))
        llm = LLMConfig(
            base_url=_env("LMSTUDIO_BASE_URL", llm_data.get("base_url", LLMConfig.base_url)),
            api_key=_env("LMSTUDIO_API_KEY", llm_data.get("api_key", LLMConfig.api_key)),
            model=_env("LOCAL_AGENT_MODEL", llm_data.get("model", LLMConfig.model)),
            embedding_model=_env(
                "LOCAL_AGENT_EMBEDDING_MODEL",
                llm_data.get("embedding_model", LLMConfig.embedding_model),
            ),
            temperature=float(llm_data.get("temperature", LLMConfig.temperature)),
            context_window=int(llm_data.get("context_window", LLMConfig.context_window)),
            request_timeout=float(llm_data.get("request_timeout", LLMConfig.request_timeout)),
        )

        tools_data = dict(data.get("tools", {}))
        shell_data = dict(tools_data.get("shell", {}))
        code_data = dict(tools_data.get("code_exec", {}))
        rag_data = dict(tools_data.get("rag", {}))
        web_data = dict(tools_data.get("web", {}))
        tools = ToolsConfig(
            shell=ShellToolConfig(
                enabled=bool(shell_data.get("enabled", ShellToolConfig.enabled)),
                timeout=float(shell_data.get("timeout", ShellToolConfig.timeout)),
                max_output_chars=int(
                    shell_data.get("max_output_chars", ShellToolConfig.max_output_chars)
                ),
                denied_patterns=list(
                    shell_data.get("denied_patterns", DEFAULT_DENIED_SHELL_PATTERNS)
                ),
            ),
            code_exec=CodeExecToolConfig(
                enabled=bool(code_data.get("enabled", CodeExecToolConfig.enabled)),
                timeout=float(code_data.get("timeout", CodeExecToolConfig.timeout)),
                max_output_chars=int(
                    code_data.get("max_output_chars", CodeExecToolConfig.max_output_chars)
                ),
            ),
            rag=RagToolConfig(
                enabled=bool(rag_data.get("enabled", RagToolConfig.enabled)),
                chunk_size=int(rag_data.get("chunk_size", RagToolConfig.chunk_size)),
                chunk_overlap=int(rag_data.get("chunk_overlap", RagToolConfig.chunk_overlap)),
                top_k=int(rag_data.get("top_k", RagToolConfig.top_k)),
                include_extensions=list(
                    rag_data.get("include_extensions", RagToolConfig().include_extensions)
                ),
            ),
            web=WebToolConfig(
                enabled=bool(web_data.get("enabled", WebToolConfig.enabled)),
                search_enabled=bool(web_data.get("search_enabled", WebToolConfig.search_enabled)),
                timeout=float(web_data.get("timeout", WebToolConfig.timeout)),
                max_content_chars=int(
                    web_data.get("max_content_chars", WebToolConfig.max_content_chars)
                ),
                max_results=int(web_data.get("max_results", WebToolConfig.max_results)),
                domain_policy=str(web_data.get("domain_policy", WebToolConfig.domain_policy)),
                allowlist=list(web_data.get("allowlist", [])),
                denylist=list(web_data.get("denylist", [])),
                block_private_addresses=bool(
                    web_data.get("block_private_addresses", WebToolConfig.block_private_addresses)
                ),
                user_agent=str(web_data.get("user_agent", WebToolConfig.user_agent)),
                max_redirects=int(web_data.get("max_redirects", WebToolConfig.max_redirects)),
            ),
        )

        ctx_data = dict(data.get("context", {}))
        context = ContextConfig(
            response_reserve_tokens=int(
                ctx_data.get("response_reserve_tokens", ContextConfig.response_reserve_tokens)
            ),
            trigger_ratio=float(ctx_data.get("trigger_ratio", ContextConfig.trigger_ratio)),
            recent_messages_kept=int(
                ctx_data.get("recent_messages_kept", ContextConfig.recent_messages_kept)
            ),
            chars_per_token=float(ctx_data.get("chars_per_token", ContextConfig.chars_per_token)),
        )

        return cls(
            llm=llm,
            tools=tools,
            context=context,
            max_iterations=int(data.get("max_iterations", cls.max_iterations)),
            state_dir=str(data.get("state_dir", cls.state_dir)),
        )
