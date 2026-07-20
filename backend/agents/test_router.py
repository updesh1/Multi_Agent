"""Basic unit tests for agent routing."""

from agents.router import route_message


def test_billing_route() -> None:
    result = route_message("Why was my card charged twice?")
    assert result.names[0] == "billing"


def test_multi_agent_route() -> None:
    result = route_message("I paid for Premium, but my account is still locked.")
    assert "billing" in result.names
    assert "technical" in result.names


def test_general_fallback() -> None:
    result = route_message("Hello, can you help me?")
    assert result.names == ["general"]


def test_keyword_uses_word_boundaries() -> None:
    result = route_message("A billion people use software.")
    assert "billing" not in result.names

