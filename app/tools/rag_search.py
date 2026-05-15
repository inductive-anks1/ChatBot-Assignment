from langchain_core.tools import tool
from app.rag import vector_store

# Active document_id is set at request time before the agent runs
_active_document_id: str | None = None


def set_active_document(document_id: str | None):
    global _active_document_id
    _active_document_id = document_id


@tool
def search_documents(query: str) -> str:
    """Search the uploaded document for information relevant to the query."""
    if not _active_document_id:
        return "No document has been uploaded. Cannot search documents."
    chunks = vector_store.search(_active_document_id, query)
    if not chunks:
        return "No relevant content found in the document for this query."
    return "\n\n---\n\n".join(chunks)
