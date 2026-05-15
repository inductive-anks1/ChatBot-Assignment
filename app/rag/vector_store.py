import os
import pickle
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from app.config import FAISS_INDEX_PATH

_model = SentenceTransformer("all-MiniLM-L6-v2")

# In-memory storage per document_id
_indexes: dict[str, faiss.IndexFlatL2] = {}
_chunks: dict[str, list[str]] = {}


def add_document(document_id: str, chunks: list[str]):
    embeddings = _model.encode(chunks, convert_to_numpy=True)
    index = faiss.IndexFlatL2(embeddings.shape[1])
    index.add(embeddings.astype(np.float32))
    _indexes[document_id] = index
    _chunks[document_id] = chunks
    _save(document_id)


def search(document_id: str, query: str, top_k: int = 3) -> list[str]:
    if document_id not in _indexes:
        _load(document_id)
    if document_id not in _indexes:
        return []

    query_vec = _model.encode([query], convert_to_numpy=True).astype(np.float32)
    _, indices = _indexes[document_id].search(query_vec, top_k)
    chunks = _chunks[document_id]
    return [chunks[i] for i in indices[0] if i < len(chunks)]


def _save(document_id: str):
    os.makedirs(FAISS_INDEX_PATH, exist_ok=True)
    faiss.write_index(_indexes[document_id], f"{FAISS_INDEX_PATH}/{document_id}.index")
    with open(f"{FAISS_INDEX_PATH}/{document_id}.chunks", "wb") as f:
        pickle.dump(_chunks[document_id], f)


def _load(document_id: str):
    index_path = f"{FAISS_INDEX_PATH}/{document_id}.index"
    chunks_path = f"{FAISS_INDEX_PATH}/{document_id}.chunks"
    if os.path.exists(index_path) and os.path.exists(chunks_path):
        _indexes[document_id] = faiss.read_index(index_path)
        with open(chunks_path, "rb") as f:
            _chunks[document_id] = pickle.load(f)
