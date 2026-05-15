from langchain_core.tools import tool
from tavily import TavilyClient
from app.config import TAVILY_API_KEY


@tool
def web_search(query: str) -> str:
    """Search the web for current information about a topic."""
    client = TavilyClient(api_key=TAVILY_API_KEY)
    results = client.search(query, max_results=3)
    snippets = [r["content"] for r in results.get("results", [])]
    return "\n\n".join(snippets) if snippets else "No results found."
