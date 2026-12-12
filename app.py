from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
import os
import threading
import time
import urllib.request
from pathlib import Path
from dotenv import load_dotenv

from database.metrics import get_metrics
from database.postgres_sql import create_database
from database.create_table import create_tables
from database.monitoring import ensure_monitoring_tables
from llm.azure_openai import is_llm_configured
from vectorstore.create_index import create_index
from routes.ingestion import router as ingestion_router
from routes.chat import router as chat_router
from routes.health import router as health_router
from routes.monitoring import router as monitoring_router

load_dotenv()

app = FastAPI(
    title="AI-Powered Investor Intelligence Platform"
)


def _background_seed_if_empty() -> None:
    """In cloud deployments (e.g. HF Spaces), ingest bundled PDFs once in background if DB is empty."""
    try:
        if get_metrics():
            return
        if not is_llm_configured():
            print("Skipping auto-ingest: no LLM API key configured yet.")
            return
        raw_dir = Path("data/raw_pdfs")
        if not raw_dir.exists() or not list(raw_dir.glob("*.pdf")):
            return

        # Wait up to 90s only when Ollama embeddings are explicitly configured
        ollama_model = (os.getenv("OLLAMA_EMBEDDING_MODEL") or "").strip()
        emb_provider = (os.getenv("EMBEDDING_PROVIDER") or "").strip().lower()
        if ollama_model and emb_provider in ("", "ollama"):
            ollama_base = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434/v1").rstrip("/")
            tags_url = ollama_base.replace("/v1", "") + "/api/tags"
            for _ in range(45):
                try:
                    with urllib.request.urlopen(tags_url, timeout=2) as resp:
                        body = resp.read().decode("utf-8", errors="ignore")
                        if ollama_model in body:
                            break
                except Exception:
                    pass
                time.sleep(2)

        from ingestion.ingest_documents import ingest_directory
        print("Starting background initial ingestion of data/raw_pdfs...")
        ingest_directory(
            str(raw_dir),
            only_changed=True,
            inter_file_delay=25.0,
            reuse_existing_markdown=True,
        )
        print("Background initial ingestion complete.")
    except Exception as exc:
        print(f"Warning: Background auto-ingest failed: {exc}")


@app.on_event("startup")
def startup_event():
    """
    Initialize database and vector index on app startup.
    """
    create_database()
    create_tables()
    ensure_monitoring_tables()

    try:
        create_index(
            endpoint=os.getenv("AZURE_SEARCH_ENDPOINT"),
            api_key=os.getenv("AZURE_SEARCH_API_KEY"),
            index_name=os.getenv("AZURE_SEARCH_INDEX_NAME")
        )
    except Exception as e:
        print(f"Warning: Could not create vector index: {e}")

    if os.getenv("AUTO_INGEST_ON_EMPTY", "").lower() in ("1", "true", "yes"):
        threading.Thread(target=_background_seed_if_empty, daemon=True).start()

app.include_router(
    ingestion_router,
    prefix="/api",
    tags=["Ingestion"]
)

app.include_router(
    chat_router,
    prefix="/api",
    tags=["Chat"]
)

app.include_router(
    monitoring_router,
    prefix="/api",
    tags=["Monitoring"]
)

app.include_router(
    health_router,
    tags=["Health"]
)

app.mount(
    "/static",
    StaticFiles(directory="static"),
    name="static"
)

templates = Jinja2Templates(
    directory="templates"
)


@app.get("/")
def dashboard(request: Request):
    """
    Render dashboard UI.
    """
    metrics = get_metrics()

    return templates.TemplateResponse(
        request=request,
        name="dashboard.html",
        context={
            "metrics": metrics,
            "total_companies": len(metrics),
            "total_reports": len(metrics)
        }
    )


@app.get("/api/metrics")
def metrics():
    """
    Return KPI metrics.
    """
    return JSONResponse(
        content=get_metrics()
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000
    )