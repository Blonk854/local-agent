"""A lightweight local vector index: SQLite for storage, NumPy for similarity.

This avoids heavy vector-database dependencies (which often lack wheels on the
newest Python) while still giving fast cosine search over a personal corpus of
research notes, code, and PDFs.
"""

from __future__ import annotations

import logging
import sqlite3
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..config import RagToolConfig
from .embeddings import EmbedderProtocol

log = logging.getLogger("local_agent.rag")

_EMBED_BATCH = 64


def chunk_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Split text into overlapping character windows, preferring whitespace breaks."""
    text = text.strip()
    if not text:
        return []
    if chunk_size <= 0:
        return [text]
    step = max(1, chunk_size - max(0, overlap))
    chunks: list[str] = []
    start = 0
    n = len(text)
    while start < n:
        end = min(start + chunk_size, n)
        # Try to end on a whitespace boundary for cleaner chunks.
        if end < n:
            window = text.rfind(" ", start + step // 2, end)
            if window != -1 and window > start:
                end = window
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= n:
            break
        start = end - overlap if end - overlap > start else end
    return chunks


@dataclass
class SearchHit:
    score: float
    source: str
    chunk_index: int
    text: str


class RagIndex:
    def __init__(self, db_path: Path, embedder: EmbedderProtocol, config: RagToolConfig) -> None:
        self.embedder = embedder
        self.config = config
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS chunks (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                source      TEXT NOT NULL,
                chunk_index INTEGER NOT NULL,
                text        TEXT NOT NULL,
                dim         INTEGER NOT NULL,
                embedding   BLOB NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_chunks_source ON chunks(source);
            """
        )
        self.conn.commit()

    @staticmethod
    def _read_text(path: Path) -> str:
        if path.suffix.lower() == ".pdf":
            try:
                from pypdf import PdfReader
            except ImportError as exc:  # pragma: no cover - optional dep
                raise RuntimeError("Reading PDFs requires the 'pypdf' package.") from exc
            reader = PdfReader(str(path))
            return "\n".join(page.extract_text() or "" for page in reader.pages)
        return path.read_text(encoding="utf-8", errors="replace")

    def count(self) -> int:
        return int(self.conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0])

    def sources(self) -> list[str]:
        rows = self.conn.execute("SELECT DISTINCT source FROM chunks ORDER BY source").fetchall()
        return [r["source"] for r in rows]

    def _delete_source(self, source: str) -> None:
        self.conn.execute("DELETE FROM chunks WHERE source = ?", (source,))

    async def ingest_file(self, path: Path) -> int:
        text = self._read_text(path)
        chunks = chunk_text(text, self.config.chunk_size, self.config.chunk_overlap)
        if not chunks:
            return 0

        source = str(path.resolve())
        self._delete_source(source)

        for batch_start in range(0, len(chunks), _EMBED_BATCH):
            batch = chunks[batch_start : batch_start + _EMBED_BATCH]
            vectors = await self.embedder.embed(batch)
            for offset, (chunk, vec) in enumerate(zip(batch, vectors)):
                arr = np.asarray(vec, dtype=np.float32)
                self.conn.execute(
                    "INSERT INTO chunks (source, chunk_index, text, dim, embedding) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (source, batch_start + offset, chunk, arr.shape[0], arr.tobytes()),
                )
        self.conn.commit()
        return len(chunks)

    async def ingest_path(self, path: Path) -> dict[str, int]:
        if path.is_dir():
            exts = {e.lower() for e in self.config.include_extensions}
            files = [p for p in sorted(path.rglob("*")) if p.is_file() and p.suffix.lower() in exts]
        elif path.is_file():
            files = [path]
        else:
            raise FileNotFoundError(f"Path not found: {path}")

        total_chunks = 0
        ingested = 0
        for file in files:
            try:
                total_chunks += await self.ingest_file(file)
                ingested += 1
            except Exception as exc:  # noqa: BLE001 - skip unreadable files, keep going
                log.warning("failed to ingest %s: %s", file, exc)
        return {"files": ingested, "chunks": total_chunks}

    async def search(self, query: str, k: int) -> list[SearchHit]:
        rows = self.conn.execute(
            "SELECT source, chunk_index, text, dim, embedding FROM chunks"
        ).fetchall()
        if not rows:
            return []

        q = await self.embedder.embed([query])
        qv = np.asarray(q[0], dtype=np.float32)
        qn = float(np.linalg.norm(qv)) or 1.0
        qv = qv / qn

        scored: list[SearchHit] = []
        for row in rows:
            if row["dim"] != qv.shape[0]:
                continue
            vec = np.frombuffer(row["embedding"], dtype=np.float32)
            denom = float(np.linalg.norm(vec)) or 1.0
            score = float(np.dot(vec, qv) / denom)
            scored.append(
                SearchHit(
                    score=score,
                    source=row["source"],
                    chunk_index=row["chunk_index"],
                    text=row["text"],
                )
            )

        scored.sort(key=lambda h: h.score, reverse=True)
        return scored[:k]

    def close(self) -> None:
        self.conn.close()
