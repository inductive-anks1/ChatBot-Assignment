from langchain_core.messages import BaseMessage

# Simple in-memory store: { session_id: [messages] }
_store: dict[str, list[BaseMessage]] = {}


def get_history(session_id: str) -> list[BaseMessage]:
    return _store.get(session_id, [])


def append_messages(session_id: str, messages: list[BaseMessage]):
    if session_id not in _store:
        _store[session_id] = []
    _store[session_id].extend(messages)


def clear_session(session_id: str):
    _store.pop(session_id, None)
