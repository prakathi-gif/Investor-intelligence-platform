import re
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_experimental.text_splitter import SemanticChunker
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

MAX_CHUNK_CHARS = 1800
CHUNK_OVERLAP_CHARS = 200
_PAGE_MARKER_RE = re.compile(r"<!--\s*page:\s*(\d+)\s*-->")


def read_markdown(markdown_file: str) -> str:
    """Read markdown content from file."""
    return Path(markdown_file).read_text(encoding="utf-8")


def _split_pages(markdown_content: str) -> list[tuple[int | None, str]]:
    """Split markdown into (page_number, text) pairs using <!-- page: N --> markers."""
    matches = list(_PAGE_MARKER_RE.finditer(markdown_content))
    if not matches:
        return [(None, markdown_content)]

    pages: list[tuple[int | None, str]] = []
    for idx, match in enumerate(matches):
        page_num = int(match.group(1))
        start = match.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(markdown_content)
        text = markdown_content[start:end].strip()
        if text:
            pages.append((page_num, text))
    return pages


def _split_single_section(
    text: str,
    page_num: int | None,
    semantic_splitter: SemanticChunker,
    sub_splitter: RecursiveCharacterTextSplitter,
) -> list[Document]:
    """Semantically chunk one section/page while guarding short pages and capping chunk size."""
    sentence_like_count = len([s for s in re.split(r"[.!?]\s+", text) if s.strip()])
    if sentence_like_count >= 3 and len(text) > 400:
        try:
            semantic_docs = semantic_splitter.create_documents([text])
        except Exception:
            semantic_docs = [Document(page_content=text)]
    else:
        semantic_docs = [Document(page_content=text)]

    bounded_docs: list[Document] = []
    for doc in semantic_docs:
        meta = dict(doc.metadata or {})
        if page_num is not None:
            meta["page_number"] = page_num
        if len(doc.page_content) > MAX_CHUNK_CHARS:
            for sub in sub_splitter.split_documents([Document(page_content=doc.page_content, metadata=meta)]):
                bounded_docs.append(sub)
        elif doc.page_content.strip():
            bounded_docs.append(Document(page_content=doc.page_content, metadata=meta))
    return bounded_docs


def chunk_markdown(
    markdown_file: str,
    embeddings,
) -> list[Document]:
    """Generate size-bounded semantic chunks from markdown, preserving PDF page numbers."""
    markdown_content = read_markdown(markdown_file)

    semantic_splitter = SemanticChunker(
        embeddings=embeddings,
        breakpoint_threshold_type="percentile",
    )
    sub_splitter = RecursiveCharacterTextSplitter(
        chunk_size=MAX_CHUNK_CHARS,
        chunk_overlap=CHUNK_OVERLAP_CHARS,
    )

    all_docs: list[Document] = []
    for page_num, page_text in _split_pages(markdown_content):
        all_docs.extend(
            _split_single_section(page_text, page_num, semantic_splitter, sub_splitter)
        )
    return all_docs


if __name__ == "__main__":
    from vectorstore import get_embeddings

    embeddings = get_embeddings()
    markdown_file = "../data/markdown/2024_Apple.md"
    chunks = chunk_markdown(markdown_file=markdown_file, embeddings=embeddings)

    print(f"Generated {len(chunks)} chunks\n")
    for index, chunk in enumerate(chunks[:3]):
        print("=" * 80)
        print(f"Chunk {index + 1} (page={chunk.metadata.get('page_number')})")
        print("=" * 80)
        print(chunk.page_content[:1000])
        print()
