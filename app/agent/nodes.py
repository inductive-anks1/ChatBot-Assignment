from langchain_core.messages import SystemMessage
from langgraph.prebuilt import ToolNode

from app.agent.tools_registry import ALL_TOOLS

SYSTEM_PROMPT = """You are a helpful AI assistant. You can:
- Answer questions from uploaded documents using the search_documents tool
- Search the web for current information using the web_search tool
- Perform math calculations using the calculate tool

Always use the search_documents tool first if the user seems to be asking about an uploaded document.
If the answer is not found in the document, say so clearly instead of making something up.
Be concise and helpful."""


def make_agent_node(llm_with_tools):
    def agent_node(state: dict) -> dict:
        messages = state["messages"]
        # Prepend system message if not already present
        if not messages or not isinstance(messages[0], SystemMessage):
            messages = [SystemMessage(content=SYSTEM_PROMPT)] + messages
        response = llm_with_tools.invoke(messages)
        return {"messages": [response]}
    return agent_node


tools_node = ToolNode(ALL_TOOLS)
