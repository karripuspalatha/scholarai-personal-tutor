"""SQLite persistence for chat conversations and quiz attempts."""

import json
import os
import sqlite3
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

from config import VECTORSTORE_DIR

HISTORY_DB_PATH = Path(
    os.getenv(
        "SCHOLARAI_HISTORY_DB",
        str(VECTORSTORE_DIR / "scholarai_history.sqlite3"),
    )
)


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def initialize_history_storage(path: Path | None = None) -> None:
    path = path or HISTORY_DB_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(path) as connection:
        connection.execute("PRAGMA foreign_keys = ON")
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS chat_sessions (
                session_id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                language TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS chat_exchanges (
                exchange_id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                payload TEXT NOT NULL,
                FOREIGN KEY (session_id) REFERENCES chat_sessions(session_id)
                    ON DELETE CASCADE
            );
            CREATE TABLE IF NOT EXISTS quiz_attempts (
                attempt_id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                source TEXT NOT NULL,
                document_id TEXT NOT NULL,
                score INTEGER NOT NULL,
                total INTEGER NOT NULL,
                percentage INTEGER NOT NULL,
                details TEXT NOT NULL,
                language TEXT NOT NULL DEFAULT 'Simple English'
            );
            """
        )
        columns = {
            row[1] for row in connection.execute("PRAGMA table_info(quiz_attempts)")
        }
        if "language" not in columns:
            connection.execute(
                "ALTER TABLE quiz_attempts ADD COLUMN language "
                "TEXT NOT NULL DEFAULT 'Simple English'"
            )


def create_chat_session(
    title: str = "New chat",
    language: str = "Simple English",
    path: Path | None = None,
) -> dict[str, str]:
    path = path or HISTORY_DB_PATH
    session_id = str(uuid.uuid4())
    timestamp = _now()
    session = {
        "session_id": session_id,
        "title": title.strip()[:80] or "New chat",
        "language": language,
        "created_at": timestamp,
        "updated_at": timestamp,
    }
    with sqlite3.connect(path) as connection:
        connection.execute(
            """
            INSERT INTO chat_sessions
                (session_id, title, language, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                session_id,
                session["title"],
                language,
                timestamp,
                timestamp,
            ),
        )
    return session


def get_chat_session(
    session_id: str, path: Path | None = None
) -> dict[str, str] | None:
    path = path or HISTORY_DB_PATH
    with sqlite3.connect(path) as connection:
        connection.row_factory = sqlite3.Row
        row = connection.execute(
            "SELECT * FROM chat_sessions WHERE session_id = ?",
            (session_id,),
        ).fetchone()
    return dict(row) if row else None


def list_chat_sessions(path: Path | None = None) -> list[dict[str, Any]]:
    path = path or HISTORY_DB_PATH
    with sqlite3.connect(path) as connection:
        connection.row_factory = sqlite3.Row
        rows = connection.execute(
            """
            SELECT s.session_id, s.title, s.language, s.created_at, s.updated_at,
                   COUNT(e.exchange_id) AS exchange_count
            FROM chat_sessions AS s
            LEFT JOIN chat_exchanges AS e ON e.session_id = s.session_id
            GROUP BY s.session_id
            ORDER BY s.updated_at DESC, s.created_at DESC
            """
        ).fetchall()
    return [dict(row) for row in rows]


def save_chat_exchange(
    session_id: str, exchange: dict[str, Any], path: Path | None = None
) -> None:
    path = path or HISTORY_DB_PATH
    timestamp = str(exchange.get("timestamp") or _now())
    with sqlite3.connect(path) as connection:
        connection.execute(
            """
            INSERT INTO chat_exchanges (session_id, timestamp, payload)
            VALUES (?, ?, ?)
            """,
            (
                session_id,
                timestamp,
                json.dumps(exchange, ensure_ascii=False),
            ),
        )
        connection.execute(
            """
            UPDATE chat_sessions
            SET title = CASE
                    WHEN title = 'New chat' THEN ?
                    ELSE title
                END,
                updated_at = ?
            WHERE session_id = ?
            """,
            (
                str(exchange.get("question", "New chat"))[:80],
                _now(),
                session_id,
            ),
        )


def load_chat_exchanges(
    session_id: str, path: Path | None = None
) -> list[dict[str, Any]]:
    path = path or HISTORY_DB_PATH
    with sqlite3.connect(path) as connection:
        rows = connection.execute(
            """
            SELECT payload FROM chat_exchanges
            WHERE session_id = ?
            ORDER BY exchange_id
            """,
            (session_id,),
        ).fetchall()
    return [json.loads(row[0]) for row in rows]


def update_chat_language(
    session_id: str, language: str, path: Path | None = None
) -> None:
    path = path or HISTORY_DB_PATH
    with sqlite3.connect(path) as connection:
        connection.execute(
            "UPDATE chat_sessions SET language = ? WHERE session_id = ?",
            (language, session_id),
        )


def clear_chat_sessions(path: Path | None = None) -> None:
    path = path or HISTORY_DB_PATH
    with sqlite3.connect(path) as connection:
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("DELETE FROM chat_sessions")


def save_quiz_attempt(
    attempt: dict[str, Any], path: Path | None = None
) -> None:
    path = path or HISTORY_DB_PATH
    with sqlite3.connect(path) as connection:
        connection.execute(
            """
            INSERT INTO quiz_attempts
                (timestamp, source, document_id, score, total, percentage, details, language)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                attempt["timestamp"],
                attempt["source"],
                attempt["document_id"],
                attempt["score"],
                attempt["total"],
                attempt["percentage"],
                json.dumps(attempt["details"], ensure_ascii=False),
                attempt.get("language", "Simple English"),
            ),
        )


def load_quiz_attempts(path: Path | None = None) -> list[dict[str, Any]]:
    path = path or HISTORY_DB_PATH
    with sqlite3.connect(path) as connection:
        connection.row_factory = sqlite3.Row
        rows = connection.execute(
            "SELECT * FROM quiz_attempts ORDER BY attempt_id"
        ).fetchall()
    return [
        {
            "timestamp": row["timestamp"],
            "source": row["source"],
            "document_id": row["document_id"],
            "score": row["score"],
            "total": row["total"],
            "percentage": row["percentage"],
            "details": json.loads(row["details"]),
            "language": row["language"],
        }
        for row in rows
    ]
