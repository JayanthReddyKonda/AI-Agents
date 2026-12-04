import os
import re
import inspect
import json
import difflib
from typing import Literal
from dotenv import find_dotenv,load_dotenv

load_dotenv(find_dotenv())

from openai import OpenAI
from langsmith import traceable


MAX_ITERATIONS = 20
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
    return round(float(price) * (1 - rate), 2)



@traceable(name="Gemini Chat", run_type="llm")
def gemini_chat(messages, stop: list[str] | None = None):
    response = client_gemini.chat.completions.create(
        model=MODEL,
        messages=messages,
        stop=stop,
        temperature=0.0,
    )
    return response.choices[0]


tools = {
        "search_products" : search_products,
        "get_discounted_price" : get_discounted_price 
}

def get_tool_desc(tools_dict) -> str:
    descriptions: list[str] = []
    for tool_name, tool_fn in tools_dict.items():
        raw_fn = inspect.unwrap(tool_fn)
        sig = inspect.signature(raw_fn)
        doc = inspect.getdoc(raw_fn) or "No description provided."
        descriptions.append(f"- {tool_name}{sig}\n  {doc}")
    return "\n\n".join(descriptions)


tools_desc = get_tool_desc(tools)
tool_names = ", ".join(tools.keys())


REACT_PROMPT = """Answer the following questions as best you can. You have access to the following tools:

{tool_descriptions}

{instructions}

Use the following format strictly:

Question: the input question you must answer
Thought: you should always think about what to do
Action: the action to take, must be one of [{tool_names}]
Action Input: the input to the action arguments separated by `|` in exact signature order (e.g. 1099.00 | premium)
Observation: the result of the action
... (this Thought/Action/Action Input/Observation can repeat N times)
Thought: I now know the final answer
Final Answer: the final answer to the original input question

Begin!

Question: {input}
Thought:{agent_scratchpad}
"""

INSTRUCTIONS = """Instructions:
- You are a store pricing assistant. Always call `search_products` first to get the exact product name and original price — never guess or assume a product name or price.
- If the product is found, always call `get_discounted_price` using the user's tier ('normal' or 'premium'), or assume 'normal' if no tier is mentioned — never calculate discounts yourself.
- Only run `get_discounted_price` after a successful execution of `search_products`.
- No MarkDown In `Final Answer:`, reply concisely with the exact product name, original price, and discounted price (or state that the product was not found).
"""


# Agent Loop
@traceable(name="Agent React Loop")
def run_agent(query: str) -> str:
    scratchpad = ""

    for _ in range(MAX_ITERATIONS):
        prompt = REACT_PROMPT.format(
            tool_descriptions=tools_desc,
            instructions=INSTRUCTIONS,
            tool_names=tool_names,
            input=query,
            agent_scratchpad=scratchpad,
        )

        choice = gemini_chat(
            messages=[{"role": "user", "content": prompt}],
            stop=["Observation:"],
        )

        text = (choice.message.content or "").strip()
        if not text:
            raise ValueError(f"Empty model response (finish_reason={choice.finish_reason!r}).")

        if "Final Answer:" in text:
            return text.split("Final Answer:", maxsplit=1)[1].strip()

        action_match = re.search(r"Action:\s*([A-Za-z_][A-Za-z0-9_]*)", text)
        input_match = re.search(r"Action Input:\s*(.+)", text)

        if not action_match or not input_match:
            scratchpad += f"{text}\nObservation: Format error. Provide 'Action:' and 'Action Input:'.\nThought:"
            continue

        action_name = action_match.group(1)
        tool_fn = tools.get(action_name)

        if tool_fn is None:
            observation: object = f"Error: Unknown tool '{action_name}'. Must be one of [{tool_names}]."
        else:
            try:
                args = [a.strip(" '\"") for a in input_match.group(1).split("|")]
                observation = tool_fn(*args)
            except (TypeError, ValueError) as err:
                observation = f"Tool error: {err}"

        scratchpad += f"{text}\nObservation: {observation}\nThought:"

    raise RuntimeError(f"Agent exceeded {MAX_ITERATIONS} iterations without finishing.")

    

def main() -> None:
    result = run_agent("what is the price of macbook for premim user")
    print(result)


if __name__== "__main__":
    main()

