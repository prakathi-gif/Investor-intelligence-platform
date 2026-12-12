import os
from pathlib import Path

import pymupdf


def _is_low_memory_env() -> bool:
    """Use lightweight PyMuPDF extraction on memory-constrained hosts like Render Free (512 MB)."""
    return bool(
        os.getenv("RENDER")
        or os.getenv("LOW_MEMORY_PDF", "").lower() in ("1", "true", "yes")
    )


def _extract_markdown_lightweight(pdf_file: Path) -> str:
    """Extract page-tagged text and Markdown tables using pure PyMuPDF without ONNX layout models."""
    parts: list[str] = []
    doc = pymupdf.open(str(pdf_file))
    try:
        for idx, page in enumerate(doc, start=1):
            chunks: list[str] = []
            text = (page.get_text("text") or "").strip()
            if text:
                chunks.append(text)
            try:
                tables = page.find_tables()
                for tbl in getattr(tables, "tables", []):
                    md_tbl = (tbl.to_markdown() or "").strip()
                    if md_tbl:
                        chunks.append(md_tbl)
            except Exception:
                pass
            if chunks:
                parts.append(f"<!-- page: {idx} -->\n\n" + "\n\n".join(chunks))
    finally:
        doc.close()
    return "\n\n".join(parts)


class PDFToMarkdownConverter:
    """Convert PDF documents to Markdown."""

    def convert_pdf(self, pdf_path: str, output_dir: str) -> str:
        """
        Convert a PDF document to Markdown.

        Args:
            pdf_path: Source PDF path.
            output_dir: Output markdown directory.

        Returns:
            Generated markdown file path.
        """
        pdf_file = Path(pdf_path)

        if not pdf_file.exists():
            raise FileNotFoundError(f"PDF file not found: {pdf_path}")

        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        if _is_low_memory_env():
            markdown_content = _extract_markdown_lightweight(pdf_file)
        else:
            import pymupdf4llm

            page_chunks = pymupdf4llm.to_markdown(str(pdf_file), page_chunks=True)
            parts: list[str] = []
            for idx, page in enumerate(page_chunks, start=1):
                meta = page.get("metadata") or {}
                page_num = meta.get("page_number") or idx
                page_text = (page.get("text") or "").strip()
                if page_text:
                    parts.append(f"<!-- page: {page_num} -->\n\n{page_text}")
            markdown_content = "\n\n".join(parts)

        markdown_file = output_path / f"{pdf_file.stem}.md"

        markdown_file.write_text(
            markdown_content,
            encoding="utf-8"
        )

        return str(markdown_file)

    def convert_directory(self, input_dir: str, output_dir: str) -> list[str]:
        """
        Convert all PDFs from a directory to Markdown.

        Args:
            input_dir: Directory containing PDF files.
            output_dir: Directory to save markdown files.

        Returns:
            List of generated markdown file paths.
        """
        input_path = Path(input_dir)
        markdown_files = []

        for pdf_file in input_path.glob("*.pdf"):
            markdown_file = self.convert_pdf(
                pdf_path=str(pdf_file),
                output_dir=output_dir
            )

            markdown_files.append(markdown_file)

        return markdown_files


if __name__ == "__main__":
    repo_root = Path(__file__).resolve().parents[1]

    input_dir = repo_root / "data" / "raw_pdfs"
    output_dir = repo_root / "data" / "markdown"

    converter = PDFToMarkdownConverter()

    markdown_files = converter.convert_directory(
        input_dir=str(input_dir),
        output_dir=str(output_dir)
    )

    print(f"Successfully converted {len(markdown_files)} PDF(s):")

    for markdown_file in markdown_files:
        print(f"  - {markdown_file}")