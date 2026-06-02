"""Durable per-project memory.

Two complementary layers:

1. ``MemoryStore`` (SQLite) - an append-only log of every message and every
   compaction summary, keyed by ACP session id and scoped to a project (cwd).
   This lets a thread be reloaded exactly (ACP ``load_session``) and lets a new
   thread pull in the latest summary of the same project.

2. A human-readable ``JOURNAL.md`` in the project's state directory - durable
   notes the agent writes (decisions, open questions, next steps) and that are
   injected into fresh sessions so resuming doesn't require re-explaining.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

JOURNAL_FILENAME = "JOURNAL.md"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class MemoryStore:
    def __init__(self, db_path: Path) -> None:
        self.path = db_path
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS sessions (
                session_id TEXT PRIMARY KEY,
                cwd        TEXT NOT NULL,
                title      TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS messages (
                id           INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id   TEXT NOT NULL,
                ts           TEXT NOT NULL,
                role         TEXT NOT NULL,
                content      TEXT,
                tool_calls   TEXT,
                tool_call_id TEXT
            );
            CREATE TABLE IF NOT EXISTS summaries (
                id         INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                ts         TEXT NOT NULL,
                content    TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_messages_session ON messages(session_id);
            CREATE INDEX IF NOT EXISTS idx_summaries_session ON summaries(session_id);
            """
        )
        self.conn.commit()

    def create_session(self, session_id: str, cwd: str, title: str | None = None) -> None:
        now = _now()
        self.conn.execute(
            "INSERT OR IGNORE INTO sessions (session_id, cwd, title, created_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (session_id, cwd, title, now, now),
        )
        self.conn.commit()

    def has_session(self, session_id: str) -> bool:
        row = self.conn.execute(
            "SELECT 1 FROM sessions WHERE session_id = ?", (session_id,)
        ).fetchone()
        return row is not None

    def append_message(self, session_id: str, message: dict[str, Any]) -> None:
        tool_calls = message.get("tool_calls")
        self.conn.execute(
            "INSERT INTO messages (session_id, ts, role, content, tool_calls, tool_call_id) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (
                session_id,
                _now(),
                message.get("role", "user"),
                message.get("content"),
                json.dumps(tool_calls) if tool_calls else None,
                message.get("tool_call_id"),
            ),
        )
        self.conn.execute(
            "UPDATE sessions SET updated_at = ? WHERE session_id = ?", (_now(), session_id)
        )
        self.conn.commit()

    def load_messages(self, session_id: str) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT role, content, tool_calls, tool_call_id FROM messages "
            "WHERE session_id = ? ORDER BY id ASC",
            (session_id,),
        ).fetchall()
        messages: list[dict[str, Any]] = []
        for row in rows:
            msg: dict[str, Any] = {"role": row["role"], "content": row["content"]}
            if row["tool_calls"]:
                msg["tool_calls"] = json.loads(row["tool_calls"])
            if row["tool_call_id"]:
                msg["tool_call_id"] = row["tool_call_id"]
            messages.append(msg)
        return messages

    def save_summary(self, session_id: str, content: str) -> None:
        self.conn.execute(
            "INSERT INTO summaries (session_id, ts, content) VALUES (?, ?, ?)",
            (session_id, _now(), content),
        )
        self.conn.commit()

    def latest_project_summary(self, cwd: str) -> str | None:
        row = self.conn.execute(
            "SELECT s.content FROM summaries s JOIN sessions ss ON s.session_id = ss.session_id "
            "WHERE ss.cwd = ? ORDER BY s.id DESC LIMIT 1",
            (cwd,),
        ).fetchone()
        return row["content"] if row else None

    def close(self) -> None:
        self.conn.close()


# --- Journal helpers ---------------------------------------------------------


def journal_path(state_dir: Path) -> Path:
    return state_dir / JOURNAL_FILENAME


def read_journal(state_dir: Path) -> str:
    path = journal_path(state_dir)
    if path.is_file():
        return path.read_text(encoding="utf-8", errors="replace")
    return ""


def append_journal(state_dir: Path, note: str) -> None:
    state_dir.mkdir(parents=True, exist_ok=True)
    path = journal_path(state_dir)
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    entry = f"\n## {stamp}\n{note.strip()}\n"
    header = "" if path.exists() else "# Project Journal\n"
    with path.open("a", encoding="utf-8") as fh:
        fh.write(header + entry)
