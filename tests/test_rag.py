"""Tests for RAG chunking and vector search (deterministic fake embedder)."""

from __future__ import annotations

from pathlib import Path

import pytest

from local_agent.config import RagToolConfig
from local_agent.rag.index import RagIndex, chunk_text

_VOCAB = ["apple", "banana", "cherry", "dog", "cat", "python", "rust", "fruit"]


class _FakeEmbedder:
    """Maps text to a bag-of-vocab-words vector so similarity is predictable."""

    async def embed(self, texts: list[str]) -> list[list[float]]:
        out = []
        for t in texts:
            tl = t.lower()
            out.append([float(tl.count(w)) for w in _VOCAB])
        return out


def test_chunk_text_overlap() -> None:
    text = "word " * 500  # 2500 chars
    chunks = chunk_text(text, chunk_size=400, overlap=50)
    assert len(chunks) > 1
    assert all(c.strip() for c in chunks)
    assert all(len(c) <= 400 for c in chunks)


def test_chunk_text_empty() -> None:
    assert chunk_text("   ", 100, 10) == []


@pytest.mark.asyncio
async def test_ingest_and_search(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text("I love python and rust programming.", encoding="utf-8")
    (tmp_path / "b.txt").write_text("Bananas and apples are fruit.", encoding="utf-8")

    index = RagIndex(tmp_path / "rag.db", _FakeEmbedder(), RagToolConfig())
    stats = await index.ingest_path(tmp_path)
    assert stats["files"] == 2
    assert index.count() >= 2

    hits = await index.search("python rust code", k=2)
    assert hits
    assert Path(hits[0].source).name == "a.txt"

    hits = await index.search("banana fruit apple", k=2)
    assert Path(hits[0].source).name == "b.txt"


@pytest.mark.asyncio
async def test_reingest_replaces_source(tmp_path: Path) -> None:
    f = tmp_path / "a.txt"
    f.write_text("python", encoding="utf-8")
    index = RagIndex(tmp_path / "rag.db", _FakeEmbedder(), RagToolConfig())
    await index.ingest_file(f)
    first = index.count()
    # Re-ingesting the same file should not duplicate chunks.
    await index.ingest_file(f)
    assert index.count() == first
