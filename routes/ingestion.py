import shutil
from pathlib import Path

from fastapi import APIRouter, File, UploadFile

from ingestion.ingest_documents import ingest_document
from vectorstore import get_embeddings, get_vector_store

router = APIRouter()


@router.post("/upload")
async def upload_document(
    file: UploadFile = File(...)
):
    upload_dir = Path("data/raw_pdfs")
    upload_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    file_path = upload_dir / file.filename

    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(
            file.file,
            buffer
        )

    embeddings = get_embeddings()
    vector_store = get_vector_store()

    ingest_document(
        pdf_path=str(file_path),
        embeddings=embeddings,
        vector_store=vector_store
    )

    return {
        "message": "Document uploaded successfully",
        "file_name": file.filename
    }
