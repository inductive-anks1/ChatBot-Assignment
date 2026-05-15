from fastapi import FastAPI
from app.routes.upload import router as upload_router
from app.routes.chat import router as chat_router

app = FastAPI(title="AI Chatbot", description="RAG + Agent chatbot using LangGraph and HuggingFace")

app.include_router(upload_router)
app.include_router(chat_router)


@app.get("/")
def root():
    return {"status": "running", "endpoints": ["/upload", "/chat"]}
