import gc
import shutil
from pathlib import Path

from fastapi import APIRouter, File, UploadFile
from fastapi.responses import JSONResponse

from ingestion.ingest_documents import ingest_document
from vectorstore import get_embeddings, get_vector_store

router = APIRouter()


@router.post("/upload")
def upload_document(
    file: UploadFile = File(...)
):
    """Upload and ingest a PDF financial report without blocking the async event loop."""
    upload_dir = Path("data/raw_pdfs")
    upload_dir.mkdir(parents=True, exist_ok=True)

    safe_name = Path(file.filename or "report.pdf").name
    file_path = upload_dir / safe_name

    try:
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        embeddings = get_embeddings()
        vector_store = get_vector_store()

        ingest_document(
            pdf_path=str(file_path),
            embeddings=embeddings,
            vector_store=vector_store
        )

        return {
            "message": "Document uploaded successfully",
            "file_name": safe_name
        }
    except Exception as exc:
        print(f"Error ingesting {safe_name}: {exc}")
        return JSONResponse(
            status_code=500,
            content={
                "message": f"Ingestion failed for {safe_name}: {exc}",
                "detail": str(exc),
            },
        )
    finally:
        gc.collect()
