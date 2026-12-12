from collections import OrderedDict
from contextlib import contextmanager
import json
import re
import sqlite3
import uuid
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from vectorstore.local_store import DEFAULT_STORE_PATH, LocalHashEmbeddings

DEFAULT_SQLITE_VECTOR_PATH = Path("data/vector_index.db")
_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "did", "do", "does",
    "for", "from", "had", "has", "have", "how", "in", "is", "it", "its",
    "of", "on", "or", "that", "the", "their", "they", "this", "to", "was",
    "were", "what", "when", "where", "which", "who", "why", "will", "with",
})


def _tokenize(text: str, drop_stopwords: bool = False) -> set[str]:
    normalized = re.sub(r"(?<=\d),(?=\d)", "", (text or "").lower())
    tokens = set(_TOKEN_RE.findall(normalized))
    if drop_stopwords:
        filtered = tokens - _STOPWORDS
        return filtered or tokens
    return tokens


class SQLiteVectorStore:
    """Indexed SQLite + NumPy float32 vector store with automatic JSON migration."""

    def __init__(
        self,
        db_path: Path | str = DEFAULT_SQLITE_VECTOR_PATH,
        legacy_json_path: Path | str = DEFAULT_STORE_PATH,
    ) -> None:
        self.db_path = Path(db_path)
        self.legacy_json_path = Path(legacy_json_path)
        self.client = self
        self._query_vec_cache: OrderedDict[tuple[str, str | None, str], np.ndarray] = OrderedDict()
        self._max_cache_size = 256
        self._init_db()
        self._migrate_legacy_json_if_empty()

    @contextmanager
    def _connect(self):
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS chunks (
                    id TEXT PRIMARY KEY,
                    company TEXT NOT NULL,
                    year TEXT NOT NULL,
                    source_file TEXT NOT NULL,
                    chunk_index INTEGER NOT NULL DEFAULT 0,
                    page_number INTEGER,
                    content TEXT NOT NULL,
                    vector BLOB NOT NULL,
                    norm REAL NOT NULL,
                    dim INTEGER NOT NULL
                )
                """
            )
            cols = {row["name"] for row in conn.execute("PRAGMA table_info(chunks)").fetchall()}
            if "page_number" not in cols:
                conn.execute("ALTER TABLE chunks ADD COLUMN page_number INTEGER")
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_chunks_company_year ON chunks (LOWER(company), year)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_chunks_source_file ON chunks (source_file)"
            )

    def _migrate_legacy_json_if_empty(self) -> None:
        if not self.legacy_json_path.exists():
            return
        with self._connect() as conn:
            count = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
            if count > 0:
                return
            try:
                records = json.loads(self.legacy_json_path.read_text(encoding="utf-8"))
            except Exception:
                return
            if not isinstance(records, list) or not records:
                return

            rows = []
            for idx, rec in enumerate(records):
                vec = np.asarray(rec.get("content_vector", []), dtype=np.float32)
                if vec.size == 0:
                    continue
                norm = float(np.linalg.norm(vec))
                rows.append(
                    (
                        str(rec.get("id") or uuid.uuid4()),
                        str(rec.get("company") or ""),
                        str(rec.get("year") or ""),
                        str(rec.get("source_file") or ""),
                        idx,
                        str(rec.get("content") or ""),
                        vec.tobytes(),
                        norm,
                        int(vec.shape[0]),
                    )
                )
            if rows:
                conn.executemany(
                    """
                    INSERT OR REPLACE INTO chunks
                    (id, company, year, source_file, chunk_index, content, vector, norm, dim)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    rows,
                )
                print(f"Migrated {len(rows)} chunks from {self.legacy_json_path} into {self.db_path}.")

    def upload_chunks(
        self,
        chunks,
        embeddings,
        company: str,
        year: str,
        source_file: str,
    ) -> None:
        """Store embedded document chunks in SQLite, replacing prior chunks for the same file."""
        texts = [chunk.page_content for chunk in chunks]
        vectors = embeddings.embed_documents(texts) if texts else []

        rows = []
        for idx, (chunk, raw_vec) in enumerate(zip(chunks, vectors)):
            text = chunk.page_content
            meta = getattr(chunk, "metadata", None) or {}
            page_num = meta.get("page_number")
            vec = np.asarray(raw_vec, dtype=np.float32)
            norm = float(np.linalg.norm(vec))
            rows.append(
                (
                    str(uuid.uuid4()),
                    company,
                    str(year),
                    source_file,
                    idx,
                    int(page_num) if page_num is not None else None,
                    text,
                    vec.tobytes(),
                    norm,
                    int(vec.shape[0]),
                )
            )

        with self._connect() as conn:
            conn.execute("DELETE FROM chunks WHERE source_file = ?", (source_file,))
            if rows:
                conn.executemany(
                    """
                    INSERT INTO chunks
                    (id, company, year, source_file, chunk_index, page_number, content, vector, norm, dim)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    rows,
                )

        print(f"Stored {len(rows)} chunks in SQLite vector index {self.db_path}.")

    def search(
        self,
        query: str,
        embeddings=None,
        company: str | None = None,
        year: int | str | None = None,
        top_k: int = 20,
    ) -> list[SimpleNamespace]:
        """Retrieve top-k chunks using indexed metadata filtering and vectorized cosine + keyword scoring."""
        clauses: list[str] = []
        params: list[str] = []
        if company and company.strip():
            clauses.append("LOWER(company) = LOWER(?)")
            params.append(company.strip())
        if year is not None and str(year).strip():
            clauses.append("year = ?")
            params.append(str(year).strip())

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT id, company, year, source_file, chunk_index, page_number, content, vector, norm, dim FROM chunks {where_sql}"

        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()

        if not rows:
            return []

        embedder = embeddings or LocalHashEmbeddings()
        cache_key = (
            type(embedder).__name__,
            getattr(embedder, "model", None),
            query,
        )
        if cache_key in self._query_vec_cache:
            self._query_vec_cache.move_to_end(cache_key)
            q_vec = self._query_vec_cache[cache_key]
        else:
            q_vec = np.asarray(embedder.embed_query(query), dtype=np.float32)
            self._query_vec_cache[cache_key] = q_vec
            if len(self._query_vec_cache) > self._max_cache_size:
                self._query_vec_cache.popitem(last=False)
        q_norm = float(np.linalg.norm(q_vec))
        q_dim = int(q_vec.shape[0])
        q_tokens = _tokenize(query, drop_stopwords=True)
        if company and company.strip():
            company_tokens = _tokenize(company, drop_stopwords=True)
            remaining_q = q_tokens - company_tokens
            if remaining_q:
                q_tokens = remaining_q

        # Group matching-dimension vectors for vectorized NumPy matrix scoring
        matching_indices: list[int] = []
        vectors_list: list[np.ndarray] = []
        norms_list: list[float] = []
        for idx, row in enumerate(rows):
            if row["dim"] == q_dim and q_norm > 0 and row["norm"] > 0:
                matching_indices.append(idx)
                vectors_list.append(np.frombuffer(row["vector"], dtype=np.float32))
                norms_list.append(float(row["norm"]))

        cos_scores = np.zeros(len(rows), dtype=np.float32)
        if matching_indices:
            mat = np.vstack(vectors_list)
            norms = np.asarray(norms_list, dtype=np.float32)
            dots = mat @ q_vec
            sims = dots / (norms * q_norm)
            for pos, row_idx in enumerate(matching_indices):
                cos_scores[row_idx] = sims[pos]

        scored: list[tuple[float, sqlite3.Row]] = []
        q_token_count = max(len(q_tokens), 1)
        for idx, row in enumerate(rows):
            doc_tokens = _tokenize(row["content"])
            overlap = len(q_tokens & doc_tokens) / q_token_count if q_tokens else 0.0
            score = 0.65 * float(cos_scores[idx]) + 0.35 * overlap
            scored.append((score, row))

        scored.sort(key=lambda item: item[0], reverse=True)
        return [
            SimpleNamespace(
                page_content=row["content"],
                metadata={
                    "company": row["company"],
                    "year": row["year"],
                    "source_file": row["source_file"],
                    "chunk_index": row["chunk_index"],
                    "page_number": row["page_number"],
                    "score": round(float(score), 4),
                },
            )
            for score, row in scored[:top_k]
        ]


class SQLiteRetriever:
    """Retriever wrapper matching AzureAISearchVectorStore / LocalRetriever invoke()."""

    def __init__(self, store: SQLiteVectorStore, embeddings=None) -> None:
        self.store = store
        self.embeddings = embeddings

    def invoke(
        self,
        query: str,
        company: str | None = None,
        year: int | None = None,
        top_k: int = 20,
    ) -> list[SimpleNamespace]:
        return self.store.search(
            query=query,
            embeddings=self.embeddings,
            company=company,
            year=year,
            top_k=top_k,
        )
