import json
import uuid
import requests
import streamlit as st

API_BASE = "http://localhost:8000"

st.set_page_config(page_title="AI Chatbot", page_icon="🤖", layout="wide")

# --- Session state init ---
if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())
if "messages" not in st.session_state:
    st.session_state.messages = []
if "document_id" not in st.session_state:
    st.session_state.document_id = None
if "doc_name" not in st.session_state:
    st.session_state.doc_name = None


# --- Sidebar ---
with st.sidebar:
    st.title("🤖 AI Chatbot")
    st.markdown("---")

    st.subheader("📄 Upload a Document")
    st.caption("Upload a PDF or .txt file to ask questions about it.")

    uploaded_file = st.file_uploader("Choose a file", type=["pdf", "txt"])

    if uploaded_file and uploaded_file.name != st.session_state.doc_name:
        with st.spinner("Processing document..."):
            response = requests.post(
                f"{API_BASE}/upload",
                files={"file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)},
            )
        if response.status_code == 200:
            data = response.json()
            st.session_state.document_id = data["document_id"]
            st.session_state.doc_name = uploaded_file.name
            st.success(f"✅ **{uploaded_file.name}** — {data['chunks_stored']} chunks stored.")
        else:
            st.error(f"Upload failed: {response.json().get('detail', 'Unknown error')}")

    if st.session_state.doc_name:
        st.info(f"Active doc: **{st.session_state.doc_name}**")
        if st.button("Remove document"):
            st.session_state.document_id = None
            st.session_state.doc_name = None
            st.rerun()

    st.markdown("---")
    st.subheader("🛠️ Tools Available")
    st.markdown("- 📄 `search_documents` — searches the uploaded doc")
    st.markdown("- 🌐 `web_search` — searches the web")
    st.markdown("- 🧮 `calculate` — evaluates math expressions")

    st.markdown("---")
    if st.button("🗑️ Clear conversation"):
        st.session_state.messages = []
        st.session_state.session_id = str(uuid.uuid4())
        st.rerun()

    st.caption(f"Session ID: `{st.session_state.session_id[:8]}...`")


# --- Render existing chat history ---
st.header("Chat")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        for tc in msg.get("tool_calls", []):
            with st.expander(f"🔧 Tool used: `{tc['tool']}`"):
                st.caption(tc["result"])


# --- Stream handler ---
class StreamCollector:
    """Streams tokens to UI and collects tool_call events on the side."""

    def __init__(self, session_id: str, message: str, document_id: str | None):
        self.session_id = session_id
        self.message = message
        self.document_id = document_id
        self.tool_calls: list[dict] = []

    def token_stream(self):
        with requests.post(
            f"{API_BASE}/chat",
            json={
                "session_id": self.session_id,
                "message": self.message,
                "document_id": self.document_id,
            },
            stream=True,
        ) as resp:
            resp.raise_for_status()
            for raw_line in resp.iter_lines():
                if not raw_line:
                    continue
                line = raw_line.decode("utf-8")
                if not line.startswith("data: "):
                    continue
                data = json.loads(line[6:])

                if data["type"] == "token":
                    yield data["content"]
                elif data["type"] == "tool_call":
                    self.tool_calls.append({"tool": data["tool"], "result": data["result"]})
                elif data["type"] == "error":
                    raise RuntimeError(data["message"])
                elif data["type"] == "done":
                    break


# --- Chat input ---
if prompt := st.chat_input("Ask anything..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    collector = StreamCollector(
        session_id=st.session_state.session_id,
        message=prompt,
        document_id=st.session_state.document_id,
    )

    with st.chat_message("assistant"):
        try:
            full_response = st.write_stream(collector.token_stream())
        except requests.exceptions.ConnectionError:
            st.error("Could not connect to the backend. Make sure the FastAPI server is running on port 8000.")
            st.stop()
        except RuntimeError as e:
            st.error(f"Agent error: {e}")
            st.stop()

        for tc in collector.tool_calls:
            with st.expander(f"🔧 Tool used: `{tc['tool']}`"):
                st.caption(tc["result"])

    st.session_state.messages.append({
        "role": "assistant",
        "content": full_response,
        "tool_calls": collector.tool_calls,
    })
    st.rerun()
