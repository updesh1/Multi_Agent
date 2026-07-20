"""Deterministic router for selecting one or more specialized agents."""

from __future__ import annotations

import re
from dataclasses import dataclass

from .base import AgentName, BaseAgent
from .billing import BILLING_AGENT
from .complaint import COMPLAINT_AGENT
from .faq import FAQ_AGENT
from .general import GENERAL_AGENT
from .product import PRODUCT_AGENT
from .technical import TECHNICAL_AGENT


AGENTS: dict[AgentName, BaseAgent] = {
    "billing": BILLING_AGENT,
    "technical": TECHNICAL_AGENT,
    "product": PRODUCT_AGENT,
    "complaint": COMPLAINT_AGENT,
    "faq": FAQ_AGENT,
    "general": GENERAL_AGENT,
}

KEYWORDS: dict[AgentName, tuple[str, ...]] = {
    "billing": (
        "bill", "billing", "charge", "charged", "payment", "paid", "invoice",
        "refund", "subscription", "renewal", "card", "transaction", "premium",
    ),
    "technical": (
        "error", "bug", "broken", "login", "password", "install", "crash",
        "locked", "access", "technical", "reset", "not working", "failed",
    ),
    "product": (
        "product", "feature", "features", "price", "pricing", "plan", "compare",
        "comparison", "available", "availability", "compatible", "warranty",
    ),
    "complaint": (
        "complaint", "angry", "frustrated", "terrible", "unhappy", "disappointed",
        "manager", "supervisor", "human", "unacceptable", "escalate",
    ),
    "faq": (
        "policy", "shipping", "delivery", "contact", "hours", "address", "faq",
        "return", "terms", "cancel", "cancellation",
    ),
    "general": (),
}


@dataclass(frozen=True, slots=True)
class RouteResult:
    agents: tuple[BaseAgent, ...]
    scores: dict[AgentName, int]
    reason: str

    @property
    def names(self) -> list[AgentName]:
        return [agent.name for agent in self.agents]

    def combined_prompt(self, *, escalated: bool = False) -> str:
        return "\n\n---\n\n".join(
            agent.system_prompt(escalated=escalated) for agent in self.agents
        )


def _keyword_matches(message: str, keyword: str) -> int:
    """Count full-word/phrase matches so `bill` does not match `billion`."""
    pattern = rf"(?<!\w){re.escape(keyword.casefold())}(?!\w)"
    return len(re.findall(pattern, message.casefold()))


def route_message(message: str, *, max_agents: int = 2) -> RouteResult:
    """Route a message to one or two relevant agents.

    The router is deterministic, fast and testable. An LLM router can be added
    later, but its result should still be validated against the names in AGENTS.
    """
    cleaned = " ".join(message.split())
    if not cleaned:
        return RouteResult(
            agents=(GENERAL_AGENT,),
            scores={},
            reason="The message was empty after normalization.",
        )

    scores: dict[AgentName, int] = {}
    for agent_name, keywords in KEYWORDS.items():
        if agent_name == "general":
            continue
        score = sum(_keyword_matches(cleaned, keyword) for keyword in keywords)
        if score:
            scores[agent_name] = score

    if not scores:
        return RouteResult(
            agents=(GENERAL_AGENT,),
            scores={},
            reason="No specialized routing keyword matched.",
        )

    ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    highest_score = ranked[0][1]
    selected_names = [
        agent_name
        for agent_name, score in ranked
        if score >= max(1, highest_score - 1)
    ][: max(1, max_agents)]
    selected_agents = tuple(AGENTS[name] for name in selected_names)
    reason = "Selected based on keyword scores: " + ", ".join(
        f"{name}={scores[name]}" for name in selected_names
    )
    return RouteResult(agents=selected_agents, scores=scores, reason=reason)


def get_agent(name: AgentName) -> BaseAgent:
    return AGENTS[name]

