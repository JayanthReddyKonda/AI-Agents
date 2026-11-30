import difflib
from typing import Literal
import json

import os
from dotenv import find_dotenv,load_dotenv
path_of_env = find_dotenv()
load_dotenv(path_of_env)


from openai import OpenAI
from openai.types.chat import ChatCompletionToolParam
from langsmith import traceable


MAX_ITERATIONS = 10
MODEL = "gemini-3.5-flash-lite"

gemini_key = api_key = os.getenv("GEMINI_API_KEY")

client_gemini = OpenAI(
    api_key=gemini_key,
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
)



catalog: dict[str, float] = {
    "ASUS VivoBook 15": 549.99,
    "MacBook Air M3": 1099.00,
    "Dell XPS 13": 999.00,
    "Logitech MX Master 3S": 99.99,
    "Sony WH-1000XM5": 348.00,
    "Samsung Galaxy S24": 799.99,
}

@traceable(run_type="tool")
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


@traceable(run_type="tool")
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


tools_for_llm: list[ChatCompletionToolParam] = [
    {
        "type": "function",
        "function": {
            "name": "search_products",
            "description": (
                "Search the product catalog for the exact name and price "
                "of the single most relevant product. Use this when a "
                "customer asks about a product or its price."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Product name or keyword to search for."
                    }
                },
                "required": ["query"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_discounted_price",
            "description": (
                "Calculate the final product price after applying the "
                "customer's membership discount. Use the original price "
                "returned by search_products."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "price": {
                        "type": "number",
                        "description": "Original price of the product."
                    },
                    "tier": {
                        "type": "string",
                        "enum": ["normal", "premium"],
                        "description": "Customer's membership tier."
                    }
                },
                "required": ["price", "tier"]
            }
        }
    }
]

@traceable(name="Gemini Chat",run_type="llm")
def gemini_chat(messages):
    response = client_gemini.chat.completions.create(model=MODEL,messages=messages,tools=tools_for_llm,tool_choice="auto")
    return response.choices[0]

# Agent Loop
@traceable(name="Product Query Agent Loop")
def run_agent(query: str) -> str:

    instructions = """
    You are a store pricing assistant. Always call `search_products` first to get the exact
    product name and original price — never guess or assume a product name or price.

    If the product is found, always call `get_discounted_price` using the user's tier
    ('normal' or 'premium'), or assume 'normal' if no tier is mentioned — never calculate
    discounts yourself.

    Only Run `get_discounted_price` after a sucessful excecution of `search_products`.

    Reply concisely with the exact product name, original price, and discounted price
    (or state that the product was not found).
    """

    # Available Funtionss
    functions = [
        search_products,
        get_discounted_price
    ]

    available_functions = {
        func.__name__: func
        for func in functions
    }
    
    messages = [
        {"role": "system", "content": instructions},
        {"role": "user", "content": query}
    ]


    for _ in range(MAX_ITERATIONS):
        ai_msg = gemini_chat(messages)


        # No tool calls means the model produced its final answer
        if ai_msg.finish_reason == "stop":
            if ai_msg.message.content:
                return ai_msg.message.content
            else:
                raise ValueError(f"No Answer Returned for finish_reson == stop")
        # Reason for stop is tool_calls present
        elif ai_msg.finish_reason == "tool_calls":

            messages.append(
                ai_msg.message.model_dump(exclude_none=True)
            )

            for tool_call in ai_msg.message.tool_calls:

                function_name = tool_call.function.name

                tool_fn = available_functions.get(function_name)

                if tool_fn is None:
                    raise ValueError(f"Unknown tool: {function_name}")

                args = json.loads(tool_call.function.arguments)
                # ** unpacking dictionary
                observation = tool_fn(**args)

                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": str(observation)
                })
        else:
            raise RuntimeError(
                f"Unexpected finish reason: {ai_msg.finish_reason}"
            )

    raise RuntimeError(f"Agent exceeded {MAX_ITERATIONS} iterations without finishing.")


    

def main() -> None:
    result = run_agent("what is the price of macbook for premim user")
    print(result)


if __name__== "__main__":
    main()