"""Frequently asked questions agent."""

from .base import BaseAgent


FAQ_AGENT = BaseAgent(
    name="faq",
    display_name="FAQ and Policy Agent",
    purpose=(
        "Answer general questions about company policies, shipping, returns, "
        "contact details, service hours and standard procedures."
    ),
    instructions=(
        "Answer directly from the knowledge base. Include important conditions, "
        "deadlines and exceptions. If policies vary by location, plan or purchase "
        "date and the required detail is missing, ask one focused question."
    ),
)

