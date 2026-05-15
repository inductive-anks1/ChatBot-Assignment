# AI Chatbot — RAG + Agent

A conversational AI chatbot built with FastAPI, LangGraph, FAISS, and a HuggingFace open-source LLM. It can answer questions from uploaded documents and autonomously use tools like web search and a calculator.

---

## Features

- **Streamlit UI** — chat interface with document upload, tool call visibility, and streaming responses
- **Streaming chat** with conversation history per session
- **Document Q&A (RAG)** — upload a PDF or text file and ask questions about it
- **Agentic tool use** via LangGraph — the LLM decides when to use tools
  - `search_documents` — searches the uploaded document (RAG)
  - `web_search` — searches the web via Tavily
  - `calculate` — evaluates math expressions

---

## Tech Stack

| Layer | Choice |
|---|---|
| Framework | FastAPI |
| Frontend | Streamlit |
| LLM | `Qwen/Qwen2.5-7B-Instruct` via HuggingFace Inference API |
| Embeddings | `sentence-transformers` (all-MiniLM-L6-v2), runs locally |
| Vector DB | FAISS (local, persisted to disk) |
| Agent | LangGraph |
| Web Search | Tavily |

---

## Setup

### 1. Clone and install dependencies

```bash
git clone <repo-url>
cd Assignment
python3 -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Set up environment variables

```bash
cp .env.example .env
```

Edit `.env` and fill in your keys:

```
HF_TOKEN=your_huggingface_token
TAVILY_API_KEY=your_tavily_api_key
FAISS_INDEX_PATH=./faiss_index
```

- **HF_TOKEN** — get it at https://huggingface.co/settings/tokens (free account). When creating the token, enable the **"Make calls to serverless Inference Providers"** permission — without it you'll get a 403 error.
- **TAVILY_API_KEY** — get it at https://app.tavily.com (free tier available)

### 3. Run the backend

```bash
venv/bin/uvicorn main:app --reload
```

The API will be available at `http://localhost:8000`. Interactive docs at `http://localhost:8000/docs`.

### 4. Run the Streamlit frontend (in a separate terminal)

```bash
venv/bin/streamlit run streamlit_app.py
```

Opens at `http://localhost:8501` — a chat UI with document upload in the sidebar.

---

## Streamlit Frontend

The frontend is a single-page chat UI that talks to the FastAPI backend.

**Sidebar:**
- Upload a PDF or `.txt` file — processed and stored automatically
- Shows the active document name with an option to remove it
- Lists the 3 available tools for reference
- "Clear conversation" button to start fresh

**Chat area:**
- Type messages in the input box at the bottom
- Responses stream token by token in real time
- Tool calls (web search, document search, calculator) appear as collapsible expanders under the response, showing which tool was used and what it returned
- Full conversation history is preserved within the session

---

## API Endpoints

### `POST /upload`
Upload a PDF or `.txt` file for document Q&A.

```bash
curl -X POST http://localhost:8000/upload \
  -F "file=@your_document.pdf"
```

Response:
```json
{ "document_id": "abc-123", "chunks_stored": 42 }
```

---

### `POST /chat`
Send a message and get a streaming response.

```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{
    "session_id": "user-1",
    "message": "What is the main topic of the document?",
    "document_id": "abc-123"
  }'
```

Omit `document_id` if you just want to chat or use web search / calculator.

**Streaming response format (Server-Sent Events):**
```
data: {"type": "tool_call", "tool": "search_documents", "result": "..."}
data: {"type": "token", "content": "Based "}
data: {"type": "token", "content": "on "}
data: {"type": "error", "message": "..."}   ← only on failure
data: {"type": "done"}
```

---

## Example Requests

**Plain chat:**
```json
{ "session_id": "s1", "message": "What is the capital of France?" }
```

**Web search:**
```json
{ "session_id": "s1", "message": "What happened in AI news this week?" }
```

**Calculator:**
```json
{ "session_id": "s1", "message": "What is sqrt(144) + 5 * 3?" }
```

**Document Q&A:**
```json
{ "session_id": "s1", "message": "Summarize the document", "document_id": "abc-123" }
```

---

## Design Decisions

- **No LangChain agent executor** — used LangGraph's `StateGraph` directly. It's simpler, more transparent, and gives fine-grained control over the agent loop.
- **RAG as a tool** — instead of always injecting document chunks into context, the LLM decides when to call `search_documents`. This is more efficient and more aligned with the agentic approach.
- **HuggingFace Inference API** — model runs on HF's servers, so no local GPU is needed. Free tier works for this demo.
- **In-memory sessions** — sessions are stored in a Python dict. This resets on server restart, which is acceptable for a demo. A production version would use Redis.
- **FAISS persisted to disk** — the index survives server restarts and is loaded on first query.
- **Streamlit frontend** — chosen for its simplicity and built-in support for streaming via `st.write_stream`. Talks to the FastAPI backend over HTTP, keeping the two layers cleanly separated.

### Fallback Note
If `Qwen/Qwen2.5-7B-Instruct` is rate-limited or unavailable on HF free tier, change `repo_id` in `app/agent/graph.py` to `meta-llama/Llama-3.1-8B-Instruct` — same setup, also supports tool calling (requires accepting the Meta license on HuggingFace).
