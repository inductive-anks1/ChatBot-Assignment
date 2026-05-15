import json
from fastapi import APIRouter
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from langchain_core.messages import HumanMessage, AIMessage

from app import session
from app.agent.graph import agent_graph
from app.tools.rag_search import set_active_document

router = APIRouter()


class ChatRequest(BaseModel):
    session_id: str
    message: str
    document_id: str | None = None


@router.post("/chat")
async def chat(request: ChatRequest):
    set_active_document(request.document_id)

    history = session.get_history(request.session_id)
    user_message = HumanMessage(content=request.message)
    input_messages = history + [user_message]

    return StreamingResponse(
        _stream_response(request.session_id, input_messages, user_message),
        media_type="text/event-stream",
    )


async def _stream_response(session_id: str, input_messages: list, user_message: HumanMessage):
    final_response = ""

    try:
        async for event in agent_graph.astream(
            {"messages": input_messages},
            stream_mode="updates",
        ):
            for node_name, node_output in event.items():
                messages = node_output.get("messages", [])
                for msg in messages:
                    if node_name == "tools":
                        data = json.dumps({"type": "tool_call", "tool": msg.name, "result": msg.content[:200]})
                        yield f"data: {data}\n\n"

                    elif node_name == "agent" and hasattr(msg, "content") and msg.content:
                        for word in msg.content.split(" "):
                            chunk = json.dumps({"type": "token", "content": word + " "})
                            yield f"data: {chunk}\n\n"
                        final_response = msg.content

    except Exception as e:
        yield f"data: {json.dumps({'type': 'error', 'message': str(e)})}\n\n"

    # Save to session history (even partial responses)
    if final_response:
        session.append_messages(session_id, [user_message, AIMessage(content=final_response)])
    yield f"data: {json.dumps({'type': 'done'})}\n\n"
