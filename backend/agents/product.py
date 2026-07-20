"""Product information agent."""

from .base import BaseAgent


PRODUCT_AGENT = BaseAgent(
    name="product",
    display_name="Product Information Agent",
    purpose=(
        "Explain products, features, plans, pricing, compatibility, availability "
        "and supported use cases."
    ),
    instructions=(
        "Compare options using only documented attributes. Separate confirmed "
        "facts from recommendations. When recommending a product or plan, connect "
        "the recommendation to the customer's stated requirements and mention "
        "important limitations."
    ),
)

