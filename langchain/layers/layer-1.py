import difflib
from typing import Literal
from dotenv import load_dotenv
load_dotenv()

from langchain_core.messages import HumanMessage,SystemMessage,ToolMessage,BaseMessage
from langchain.chat_models import init_chat_model
from langchain.tools import tool
from langsmith import traceable

from pydantic import BaseModel,Field

MAX_ITERATIONS = 10
MODEL = "google_genai:gemini-3.5-flash-lite"


class AgentResponse(BaseModel):
    """Structured pricing result for a queried product."""

    found: bool = Field(description="True if a matching product was found in the catalog")
    name: str | None = Field(default=None, description="Exact product name from search_products")
    original_price: float | None = Field(default=None, description="Original catalog price")
    discounted_price: float | None = Field(default=None, description="Final price from get_discounted_price")




catalog: dict[str, float] = {
    "ASUS VivoBook 15": 549.99,
    "MacBook Air M3": 1099.00,
    "Dell XPS 13": 999.00,
    "Logitech MX Master 3S": 99.99,
    "Sony WH-1000XM5": 348.00,
    "Samsung Galaxy S24": 799.99,
}


@tool
def search_products(query: str) -> str:
    """
    Search the catalog for the exact name and price of the single most relevant product.

    Args:
        query: The product name or keyword to search for.

    Returns:
        The exact catalog product name and price, or a not-found message.
    """
    clean_query = query.strip().lower()
    if not clean_query:
        return "No matching product found in catalog."

    lower_catalog = {name.lower(): (name, price) for name, price in catalog.items()}

    # 1. Exact or substring match
    for lower_name, (exact_name, price) in lower_catalog.items():
        if clean_query in lower_name:
            return f"{exact_name}: {price:.2f}"

    # 2. Fuzzy near-name match (matches "asusbook", rejects "laptop")
    matches = difflib.get_close_matches(
        clean_query, lower_catalog.keys(), n=1
    )
    if matches:
        exact_name, price = lower_catalog[matches[0]]
        return f"{exact_name}: {price:.2f}"

    return "No matching product found in catalog."


@tool
def get_discounted_price(price: float, tier: Literal["normal", "premium"]) -> float:
    """
    Calculate the discounted price based on the customer's membership tier.

    Args:
        price: The original price of the product.
        tier: The customer tier ('normal','premium').

    Returns:
        The final price after applying the tier discount.
    """
    discounts = {"normal": 0.05, "premium": 0.15}
    rate = discounts.get(tier.strip().lower(), 0.0)
    return round(price * (1 - rate), 2)


# Agent Loop
@traceable(name="Product Query Agent Loop")
def run_agent(query: str) -> AgentResponse:

    llm = init_chat_model(model=MODEL)
    tools = [search_products,get_discounted_price]
    tools_by_name = {t.name: t for t in tools}

    llm_with_tools = llm.bind_tools(tools=tools)
    structured_llm = llm.with_structured_output(AgentResponse)

    messages: list[BaseMessage] = [
        SystemMessage(
            content=(
                "You are a store pricing assistant. Always call `search_products` first to get the exact "
                "product name and original price — never guess or assume a product name or price. If the product "
                "is found, always call `get_discounted_price` using the user's tier(`'normal'` or `'premium'`), or assume `'normal'` if no "
                "tier is mentioned — never calculate discounts yourself. Reply concisely with the exact product "
                "name, original price, and discounted price (or state that the product was not found)."
            )
        ),
        HumanMessage(
            content=query
        )
    ]

    for _ in range(MAX_ITERATIONS):
        ai_msg = llm_with_tools.invoke(messages)
        

        # No tool calls means the model produced its final answer
        if not ai_msg.tool_calls:
            return AgentResponse.model_validate(structured_llm.invoke(messages))
        else:
            messages.append(ai_msg)
            for tool_call in ai_msg.tool_calls:
                tool_fn = tools_by_name[tool_call["name"]]
                observation = tool_fn.invoke(tool_call["args"])
                messages.append(
                    ToolMessage(
                        content=str(observation),
                        tool_call_id=tool_call["id"],
                        name=tool_call["name"],
                    )
                )

    raise RuntimeError(f"Agent exceeded {MAX_ITERATIONS} iterations without finishing.")


    

def main() -> None:
    result = run_agent("what is the price of macbook for premim user")
    print(f"Found: {result.found}")
    print(f"Product Name: {result.name}")
    print(f"Original Price: {result.original_price}")
    print(f"Discounted Price: {result.discounted_price}")



if __name__== "__main__":
    main()