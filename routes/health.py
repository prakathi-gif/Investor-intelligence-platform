import sqlite3
from pathlib import Path

from fastapi import APIRouter

from llm.azure_openai import get_chat_model, is_llm_configured
from vectorstore.sqlite_store import DEFAULT_SQLITE_VECTOR_PATH

router = APIRouter()


@router.get("/health")
def health_check():
    vector_chunks = 0
    if Path(DEFAULT_SQLITE_VECTOR_PATH).exists():
        try:
            with sqlite3.connect(DEFAULT_SQLITE_VECTOR_PATH) as conn:
                vector_chunks = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        except Exception:
            vector_chunks = -1

    return {
        "status": "healthy",
        "llm_configured": is_llm_configured(),
        "chat_model": get_chat_model(),
        "vector_chunks": vector_chunks,
    }
