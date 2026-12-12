import gc
import hashlib
import sys
import threading
import time
from pathlib import Path

from dotenv import load_dotenv

from database.monitoring import get_tracked_file_hashes, upsert_tracked_file
from database.save_metrics import save_metrics
from ingestion.pdf_to_markdown import PDFToMarkdownConverter
from ingestion.semantic_chunker import chunk_markdown
from rag.kpi_extractor_rag import extract_financial_metrics
from vectorstore import get_embeddings, get_retriever, get_vector_store

load_dotenv()

INGESTION_LOCK = threading.Lock()


def file_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_company_year(pdf_file: Path) -> tuple[str, str]:
    """Parse company and year from a PDF filename.

    Supports names like `2024_Apple.pdf` and `2024_AnnualReport_Apple.pdf`.
    """
    stem = pdf_file.stem
    parts = stem.split("_")

    if parts and parts[0].isdigit():
        year = parts[0]
        company = parts[-1]
    elif len(parts) >= 2:
        company = parts[0]
        year = parts[1]
    else:
        company = stem
        year = ""

    return company, year


def ingest_document(
    pdf_path: str,
    embeddings,
    vector_store,
    reuse_existing_markdown: bool = False,
) -> None:
    """Ingest a single PDF document and record its content hash."""
    pdf_file = Path(pdf_path)

    company, year = parse_company_year(pdf_file)
    print(f"Ingesting {pdf_file.name} as company={company!r}, year={year!r}")

    with INGESTION_LOCK:
        cached_md = Path("data/markdown") / f"{pdf_file.stem}.md"
        if reuse_existing_markdown and cached_md.exists():
            markdown_file = str(cached_md)
        else:
            converter = PDFToMarkdownConverter()
            markdown_file = converter.convert_pdf(
                pdf_path=pdf_path,
                output_dir="data/markdown"
            )

        chunks = chunk_markdown(
            markdown_file=markdown_file,
            embeddings=embeddings
        )

        print(f"Generated {len(chunks)} chunks for {pdf_file.name}")

        vector_store.upload_chunks(
            chunks=chunks,
            embeddings=embeddings,
            company=company,
            year=year,
            source_file=pdf_file.name
        )

        metrics = extract_financial_metrics(
            retriever=get_retriever(vector_store, embeddings=embeddings),
            company=company,
            year=int(year) if year.isdigit() else None
        )

        if metrics:
            save_metrics(company=company, year=int(year) if str(year).isdigit() else "", metrics=metrics)

        upsert_tracked_file(
            file_name=pdf_file.name,
            sha256=file_sha256(pdf_file),
            chunks_count=len(chunks),
        )
        gc.collect()


def ingest_directory(
    input_dir: str,
    only_changed: bool = False,
    inter_file_delay: float = 0.0,
    reuse_existing_markdown: bool = False,
) -> list[str]:
    """Ingest all PDFs (or only new/modified PDFs when only_changed=True) from a directory."""
    embeddings = get_embeddings()
    vector_store = get_vector_store()

    pdf_files = sorted(Path(input_dir).glob("*.pdf"))
    tracked = get_tracked_file_hashes() if only_changed else {}

    print(f"Found {len(pdf_files)} PDF(s)")
    processed: list[str] = []

    for pdf_file in pdf_files:
        if only_changed and tracked.get(pdf_file.name) == file_sha256(pdf_file):
            print(f"Skipping unchanged {pdf_file.name}")
            continue
        if processed and inter_file_delay > 0:
            time.sleep(inter_file_delay)
        ingest_document(
            pdf_path=str(pdf_file),
            embeddings=embeddings,
            vector_store=vector_store,
            reuse_existing_markdown=reuse_existing_markdown,
        )
        processed.append(pdf_file.name)

    return processed


if __name__ == "__main__":
    sync_mode = "--sync" in sys.argv
    ingest_directory("data/raw_pdfs", only_changed=sync_mode)
