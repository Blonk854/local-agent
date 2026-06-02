"""RAG tools: ingest documents into a local index and search them.

The index is per-project (stored under the project's state directory) and is
built lazily on first use. Search results include their source path so the model
can cite where information came from.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..config import AgentConfig
from ..rag import Embedder, RagIndex
from .base import Tool, ToolContext, ToolResult


class RagIndexProvider:
    """Caches one RagIndex per project directory, sharing a single embedder."""

    def __init__(self, config: AgentConfig) -> None:
        self._config = config
        self._embedder = Embedder(config.llm)
        self._indexes: dict[str, RagIndex] = {}

    def get(self, ctx: ToolContext) -> RagIndex:
        key = str(ctx.cwd.resolve())
        index = self._indexes.get(key)
        if index is None:
            db_path = ctx.cwd / self._config.state_dir / "rag.db"
            index = RagIndex(db_path, self._embedder, self._config.tools.rag)
            self._indexes[key] = index
        return index


class RagIngestTool(Tool):
    name = "rag_ingest"
    description = (
        "Index a file or directory into the local document store so it can be "
        "searched later with rag_search. Supports text, markdown, code, and PDFs. "
        "Use this to load research notes or reference material."
    )
    parameters = {
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": "File or directory path to ingest (absolute or relative to the project).",
            },
        },
        "required": ["path"],
    }

    def __init__(self, provider: RagIndexProvider) -> None:
        self._provider = provider

    async def run(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        raw = Path(args["path"])
        path = raw if raw.is_absolute() else (ctx.cwd / raw)
        path = path.expanduser()
        if not path.exists():
            return ToolResult.error(f"Path not found: {path}")

        index = self._provider.get(ctx)
        stats = await index.ingest_path(path)
        if stats["chunks"] == 0:
            return ToolResult(content=f"No indexable content found at {path}.")
        return ToolResult(
            content=(
                f"Indexed {stats['chunks']} chunk(s) from {stats['files']} file(s). "
                f"The index now holds {index.count()} chunk(s)."
            )
        )


class RagSearchTool(Tool):
    name = "rag_search"
    description = (
        "Search the local document index for passages relevant to a query and "
        "return the best matches with their source paths. Use this to ground "
        "answers in your indexed research material."
    )
    parameters = {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "What to search for."},
            "k": {"type": "integer", "minimum": 1, "maximum": 20, "description": "Number of results."},
        },
        "required": ["query"],
    }

    def __init__(self, provider: RagIndexProvider) -> None:
        self._provider = provider

    async def run(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        index = self._provider.get(ctx)
        if index.count() == 0:
            return ToolResult(
                content="The document index is empty. Use rag_ingest to add documents first."
            )

        k = int(args.get("k", ctx.config.tools.rag.top_k))
        hits = await index.search(args["query"], k)
        if not hits:
            return ToolResult(content="No relevant passages found.")

        blocks = []
        for i, hit in enumerate(hits, 1):
            name = Path(hit.source).name
            blocks.append(
                f"[{i}] {name} (chunk {hit.chunk_index}, score {hit.score:.3f})\n{hit.text}"
            )
        return ToolResult(content="\n\n".join(blocks))


def rag_tools(config: AgentConfig) -> list[Tool]:
    provider = RagIndexProvider(config)
    return [RagIngestTool(provider), RagSearchTool(provider)]
