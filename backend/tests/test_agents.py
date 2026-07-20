"""Tests for deterministic agent routing."""

from agents.router import route_message


def test_routes_billing_question() -> None:
    assert route_message("Why was my card charged twice?").names == ["billing"]


def test_routes_cross_domain_question() -> None:
    names = route_message("I paid for Premium but access is still locked.").names
    assert "billing" in names
    assert "technical" in names


def test_uses_general_fallback() -> None:
    assert route_message("Hello, can you help?").names == ["general"]

