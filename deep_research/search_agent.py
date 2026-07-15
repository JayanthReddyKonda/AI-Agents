from typing import Sequence
from agents import Agent, ModelSettings, function_tool
from llm import gemini_model
from ddgs import DDGS

@function_tool
def web_search(query: str) -> str:
    """Search the web and returns top results."""

    with DDGS() as ddgs:
        results = ddgs.text(query, max_results=5)

    if not results:
        return "No results found."

    output = []

    for result in results:
        output.append(
            f"Title: {result['title']}\n"
            f"Snippet: {result['body']}\n"
            f"URL: {result['href']}\n"
        )

    return "\n---\n".join(output)

INSTRUCTIONS = """
You are a research assistant. Given a search term, you search the web for that term and 
produce a concise summary of the results. The summary must 2-3 paragraphs and less than 300 words.
Capture the main points and be succinct. Reply only with the summary.
"""

settings = ModelSettings(tool_choice="required")
tools = [web_search]

search_agent = Agent(name="Search Agent", instructions=INSTRUCTIONS, tools=tools, model=gemini_model, model_settings=settings)