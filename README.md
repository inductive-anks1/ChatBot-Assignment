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

## Architecture

### System Overview

```
┌─────────────────────────────────────────────────────────────┐
│                     Streamlit UI  :8501                     │
│                                                             │
│  ┌─────────────┐        ┌──────────────────────────────┐   │
│  │   Sidebar   │        │          Chat Area           │   │
│  │─────────────│        │──────────────────────────────│   │
│  │ Upload PDF  │        │  User message                │   │
│  │   / .txt    │        │  ↓                           │   │
│  │             │        │  Streaming tokens (SSE)      │   │
│  │ Active doc  │        │  ↓                           │   │
│  │ Tool list   │        │  Tool call expanders         │   │
│  │ Clear chat  │        │  (collapsible, per tool use) │   │
│  └─────────────┘        └──────────────────────────────┘   │
└───────────────┬─────────────────────┬───────────────────────┘
                │ POST /upload        │ POST /chat (SSE stream)
                ▼                     ▼
┌─────────────────────────────────────────────────────────────┐
│                    FastAPI Backend  :8000                    │
│                                                             │
│   /upload                          /chat                    │
│   ────────                         ──────                   │
│   parse → chunk → embed            load session history     │
│         → FAISS store              → run LangGraph agent    │
│         → return doc_id            → stream SSE events      │
│                                    → save session history   │
└───────────────┬─────────────────────┬───────────────────────┘
                │                     │
      ┌─────────▼──────┐    ┌─────────▼──────────────────────┐
      │  RAG Pipeline  │    │       LangGraph Agent          │
      │────────────────│    │────────────────────────────────│
      │ sentence-      │    │  Qwen2.5-7B-Instruct (HF API) │
      │ transformers   │    │  + 3 bound tools               │
      │ (local embeds) │    │                                │
      │                │    │  START → [agent] → [tools]     │
      │ FAISS index    │◄───│             ↑___________|      │
      │ (disk-backed)  │    │         → END                  │
      └────────────────┘    └────────────┬───────────────────┘
                                         │ tool calls
                            ┌────────────▼───────────────────┐
                            │           Tools                │
                            │  search_documents → FAISS      │
                            │  web_search       → Tavily API │
                            │  calculate        → AST eval   │
                            └────────────────────────────────┘
```

---

### Flow 1 — Document Upload

When a user uploads a file, it goes through a 4-step pipeline before being stored:

```
User uploads file (PDF or .txt)
        │
        ▼
┌───────────────┐
│  Parse file   │  pypdf for PDF → extracts text page by page
│               │  .txt → decoded as UTF-8
└───────┬───────┘
        │  raw text string
        ▼
┌───────────────┐
│  Chunk text   │  Split into 500-character windows
│               │  with 50-character overlap between chunks
│               │  (overlap preserves context at boundaries)
└───────┬───────┘
        │  list of ~N chunks
        ▼
┌───────────────┐
│  Embed chunks │  sentence-transformers: all-MiniLM-L6-v2
│               │  runs locally, no API key needed
│               │  produces 384-dim float vectors
└───────┬───────┘
        │  numpy array of embeddings
        ▼
┌───────────────┐
│  Store in     │  FAISS IndexFlatL2 (exact L2 nearest-neighbour)
│  FAISS index  │  index + raw chunks saved to disk as:
│               │    faiss_index/<doc_id>.index
│               │    faiss_index/<doc_id>.chunks
└───────┬───────┘
        │
        ▼
  {"document_id": "uuid", "chunks_stored": N}
```

The `document_id` is a UUID returned to the frontend and included in every subsequent chat request so the agent knows which index to search.

---

### Flow 2 — Chat & Agent Loop

Every `/chat` request runs the full LangGraph agent loop:

```
POST /chat  { session_id, message, document_id }
        │
        ├─ load conversation history (in-memory store, keyed by session_id)
        ├─ append new HumanMessage
        │
        ▼
┌─────────────────────────────────────────────────────────┐
│                   LangGraph StateGraph                  │
│                                                         │
│   state = { messages: [SystemMsg, ...history, HumanMsg] }
│                                                         │
│   ┌──────────┐   always    ┌──────────┐                │
│   │  START   │────────────►│  agent   │                │
│   └──────────┘             │  node    │                │
│                            └────┬─────┘                │
│                                 │                       │
│                   tools_condition (checks tool_calls)   │
│                        │              │                 │
│                 has tool calls    no tool calls         │
│                        │              │                 │
│                        ▼              ▼                 │
│                  ┌──────────┐      ┌─────┐             │
│                  │  tools   │      │ END │             │
│                  │  node    │      └─────┘             │
│                  └────┬─────┘                          │
│                       │  tool results appended          │
│                       └──────────► agent node (loop)   │
└─────────────────────────────────────────────────────────┘
        │
        │  agent produces final AIMessage
        ▼
  stream tokens → SSE → Streamlit
  save [HumanMessage, AIMessage] to session history
```

**The agent node** prepends the system prompt on every invocation if it isn't already the first message, then calls `llm_with_tools.invoke(messages)`. The LLM returns either a plain text response or a response with one or more `tool_calls` attached.

**The tools node** is LangGraph's built-in `ToolNode` — it inspects the tool_calls on the last AI message, executes each tool, and appends a `ToolMessage` per result back into the state.

**The loop** continues until the LLM produces a response with no tool calls, at which point `tools_condition` routes to END.

---

### Flow 3 — Tool Decision Examples

The LLM autonomously decides which tool (if any) to call based on the user's message:

| User message | Tool called | Why |
|---|---|---|
| `"What is the capital of France?"` | *(none)* | LLM knows this from training data |
| `"Summarize the uploaded report"` | `search_documents` | Needs document content |
| `"What happened in AI news today?"` | `web_search` | Needs current information |
| `"What is sqrt(144) + 5 * 3?"` | `calculate` | Math expression to evaluate |
| `"What does the doc say about Q3 revenue, and convert it to EUR at 1.08?"` | `search_documents` → `calculate` | Two sequential tool calls |

---

### Project Structure

```
Assignment/
├── main.py                     # FastAPI app entry point
├── streamlit_app.py            # Streamlit chat UI
├── requirements.txt
├── .env.example
│
└── app/
    ├── config.py               # Loads env vars (HF_TOKEN, TAVILY_API_KEY, etc.)
    ├── session.py              # In-memory conversation history store
    │
    ├── routes/
    │   ├── upload.py           # POST /upload — parse, chunk, embed, store
    │   └── chat.py             # POST /chat  — run agent, stream SSE
    │
    ├── agent/
    │   ├── graph.py            # LangGraph StateGraph definition
    │   ├── nodes.py            # agent_node (LLM call) + tools_node
    │   └── tools_registry.py  # ALL_TOOLS list
    │
    ├── rag/
    │   ├── parser.py           # PDF + .txt parsing
    │   ├── chunker.py          # 500-char sliding window chunker
    │   └── vector_store.py     # FAISS index: add, search, persist, load
    │
    └── tools/
        ├── rag_search.py       # search_documents tool (queries FAISS)
        ├── web_search.py       # web_search tool (Tavily API)
        └── calculator.py       # calculate tool (safe AST eval)
```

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
