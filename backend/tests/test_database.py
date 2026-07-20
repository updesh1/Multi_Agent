"""Tests for conversation and escalation persistence."""

from pathlib import Path

from database import Database, SupportRepository


def make_repository(tmp_path: Path) -> SupportRepository:
    database = Database(tmp_path / "test-support.db")
    database.initialize()
    return SupportRepository(database)


def test_stores_conversation_in_order(tmp_path: Path) -> None:
    repository = make_repository(tmp_path)
    session_id = repository.create_session("session-1")
    repository.add_message(session_id=session_id, role="user", content="Hello")
    repository.add_message(
        session_id=session_id,
        role="assistant",
        content="How can I help?",
        agents=["general"],
    )
    history = repository.get_history(session_id)
    assert [item["role"] for item in history] == ["user", "assistant"]
    assert history[1]["agents"] == ["general"]


def test_creates_and_updates_escalation(tmp_path: Path) -> None:
    repository = make_repository(tmp_path)
    session_id = repository.create_session("session-2")
    escalation_id = repository.create_escalation(
        session_id=session_id, reason="Customer requested a human."
    )
    assert repository.update_escalation_status(escalation_id, "resolved")
    escalations = repository.list_escalations(session_id)
    assert escalations[0]["status"] == "resolved"

