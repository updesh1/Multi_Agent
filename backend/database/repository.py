"""Persistence operations for conversations and escalations."""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from typing import Literal

from .connection import Database


Role = Literal["user", "assistant"]
EscalationStatus = Literal["open", "in_progress", "resolved", "closed"]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class SupportRepository:
    def __init__(self, database: Database) -> None:
        self.database = database

    def create_session(self, session_id: str | None = None) -> str:
        session_id = session_id or str(uuid.uuid4())
        timestamp = utc_now()
        with self.database.connect() as connection:
            connection.execute(
                """
                INSERT OR IGNORE INTO sessions (id, created_at, updated_at)
                VALUES (?, ?, ?)
                """,
                (session_id, timestamp, timestamp),
            )
        return session_id

    def session_exists(self, session_id: str) -> bool:
        with self.database.connect() as connection:
            row = connection.execute(
                "SELECT 1 FROM sessions WHERE id = ?", (session_id,)
            ).fetchone()
        return row is not None

    def add_message(
        self,
        *,
        session_id: str,
        role: Role,
        content: str,
        agents: list[str] | None = None,
        sources: list[dict] | None = None,
        escalated: bool = False,
    ) -> str:
        if role not in {"user", "assistant"}:
            raise ValueError("role must be 'user' or 'assistant'")
        if not content.strip():
            raise ValueError("message content cannot be empty")

        self.create_session(session_id)
        message_id = str(uuid.uuid4())
        timestamp = utc_now()
        with self.database.connect() as connection:
            connection.execute(
                """
                INSERT INTO messages
                (id, session_id, role, content, agents_json, sources_json,
                 escalated, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    message_id,
                    session_id,
                    role,
                    content.strip(),
                    json.dumps(agents or []),
                    json.dumps(sources or []),
                    int(escalated),
                    timestamp,
                ),
            )
            connection.execute(
                "UPDATE sessions SET updated_at = ? WHERE id = ?",
                (timestamp, session_id),
            )
        return message_id

    def get_history(self, session_id: str, *, limit: int = 20) -> list[dict]:
        if limit <= 0:
            return []
        with self.database.connect() as connection:
            rows = connection.execute(
                """
                SELECT id, session_id, role, content, agents_json, sources_json,
                       escalated, created_at
                FROM messages
                WHERE session_id = ?
                ORDER BY created_at DESC, rowid DESC
                LIMIT ?
                """,
                (session_id, limit),
            ).fetchall()
        history = []
        for row in reversed(rows):
            item = dict(row)
            item["agents"] = json.loads(item.pop("agents_json"))
            item["sources"] = json.loads(item.pop("sources_json"))
            item["escalated"] = bool(item["escalated"])
            history.append(item)
        return history

    def create_escalation(self, *, session_id: str, reason: str) -> str:
        if not reason.strip():
            raise ValueError("escalation reason cannot be empty")
        self.create_session(session_id)
        escalation_id = str(uuid.uuid4())
        timestamp = utc_now()
        with self.database.connect() as connection:
            connection.execute(
                """
                INSERT INTO escalations
                (id, session_id, reason, status, created_at, updated_at)
                VALUES (?, ?, ?, 'open', ?, ?)
                """,
                (escalation_id, session_id, reason.strip(), timestamp, timestamp),
            )
        return escalation_id

    def update_escalation_status(
        self, escalation_id: str, status: EscalationStatus
    ) -> bool:
        allowed = {"open", "in_progress", "resolved", "closed"}
        if status not in allowed:
            raise ValueError(f"Unsupported escalation status: {status}")
        with self.database.connect() as connection:
            cursor = connection.execute(
                """
                UPDATE escalations SET status = ?, updated_at = ? WHERE id = ?
                """,
                (status, utc_now(), escalation_id),
            )
        return cursor.rowcount > 0

    def list_escalations(
        self, session_id: str, *, status: EscalationStatus | None = None
    ) -> list[dict]:
        query = "SELECT * FROM escalations WHERE session_id = ?"
        parameters: list[str] = [session_id]
        if status is not None:
            query += " AND status = ?"
            parameters.append(status)
        query += " ORDER BY created_at DESC"
        with self.database.connect() as connection:
            rows = connection.execute(query, parameters).fetchall()
        return [dict(row) for row in rows]

