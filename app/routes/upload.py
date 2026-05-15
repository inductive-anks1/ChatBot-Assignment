import uuid
from fastapi import APIRouter, UploadFile, File, HTTPException

from app.rag.parser import parse_file
from app.rag.chunker import chunk_text
from app.rag import vector_store

router = APIRouter()


@router.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    if not (file.filename.endswith(".pdf") or file.filename.endswith(".txt")):
        raise HTTPException(status_code=400, detail="Only PDF and .txt files are supported.")

    file_bytes = await file.read()
    text = parse_file(file_bytes, file.filename)

    if not text.strip():
        raise HTTPException(status_code=400, detail="Could not extract text from the file.")

    chunks = chunk_text(text)
    document_id = str(uuid.uuid4())
    vector_store.add_document(document_id, chunks)

    return {"document_id": document_id, "chunks_stored": len(chunks)}
