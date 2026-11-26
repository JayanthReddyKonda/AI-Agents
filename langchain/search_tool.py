from dotenv import load_dotenv
load_dotenv()

from langchain_core.messages import HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_tavily import TavilySearch

tavily_search = TavilySearch(
    max_results=5,
    search_depth="basic"
)

llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")

@tool
def search(query: str) -> str:
    """
    Tool to Search the internet for information about a person or topic.
    Args:
        query: The query to search for
    Retrurns:
        The search result
    """

    response = tavily_search.invoke({"query": query})
    results = response.get("results", [])

    if not results:
        return "No search results found."

    return "\n\n".join(
        f"Title: {item.get('title')}\nURL: {item.get('url')}\nSnippet: {item.get('content')}"
        for item in results
    )



def main():

    agent = create_agent(
        model=llm, 
        tools=[search],
        system_prompt = (
        "Use the search tool to look up the person, summarize them in 10 to 12 words, "
        "and provide their verified social link or state 'No social link found.' "
        "Return ONLY those two lines with no intro text, quotes, or markdown."
        )
    )

    result = agent.invoke({"messages":[HumanMessage("Jayanth Reddy Konda,Hyderabad")]})

    print(result["messages"][-1].text)

    


if __name__== "__main__":
    main()