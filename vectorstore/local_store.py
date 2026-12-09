import hashlib
import json
import os
import re
import uuid
from pathlib import Path
from types import SimpleNamespace

import numpy as np

DEFAULT_STORE_PATH = Path("data/local_vectorstore.json")
_TOKEN_RE = re.compile(r"[a-z0-9]+")


def is_configured(value: str | None) -> bool:
    """Return True when a config value is set and not a template placeholder."""
    if not value:
        return False
    stripped = value.strip()
    return bool(stripped) and "your-" not in stripped


def is_azure_search_configured() -> bool:
    """Return True when Azure AI Search credentials are configured."""
    return all(
        is_configured(os.getenv(key))
        for key in ("AZURE_SEARCH_ENDPOINT", "AZURE_SEARCH_API_KEY", "AZURE_SEARCH_INDEX_NAME")
    )


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


class LocalHashEmbeddings:
    """Lightweight offline embeddings using signed feature hashing and numpy."""

    def __init__(self, dimensions: int = 512) -> None:
        self.dimensions = dimensions

    def embed_query(self, text: str) -> list[float]:
        """Embed a single text string into a normalized vector."""
        vec = np.zeros(self.dimensions, dtype=np.float32)
        tokens = _tokenize(text)
        if not tokens:
            return vec.tolist()

        # Include unigrams and bigrams for better semantic matching
        features = list(tokens)
        features.extend(f"{tokens[i]}_{tokens[i + 1]}" for i in range(len(tokens) - 1))

        for feat in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            val = int.from_bytes(digest, "little")
            idx = val % self.dimensions
            sign = 1.0 if ((val >> 63) & 1) == 0 else -1.0
            vec[idx] += sign

        norm = float(np.linalg.norm(vec))
        if norm > 0:
            vec /= norm
        return vec.tolist()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed a list of text strings."""
        return [self.embed_query(t) for t in texts]


class LocalVectorStore:
    """File-backed local vector store compatible with AzureAISearchVectorStore."""

    def __init__(self, store_path: Path | str = DEFAULT_STORE_PATH) -> None:
        self.store_path = Path(store_path)
        self.client = self
        self._records: list[dict] = self._load()

    def _load(self) -> list[dict]:
        if not self.store_path.exists():
            return []
        try:
            data = json.loads(self.store_path.read_text(encoding="utf-8"))
            return data if isinstance(data, list) else []
        except Exception:
            return []

    def _save(self) -> None:
        self.store_path.parent.mkdir(parents=True, exist_ok=True)
        self.store_path.write_text(json.dumps(self._records), encoding="utf-8")

    def upload_chunks(
        self,
        chunks,
        embeddings,
        company: str,
        year: str,
        source_file: str,
    ) -> None:
        """Store embedded document chunks locally, replacing prior chunks for the same file."""
        self._records = [r for r in self._records if r.get("source_file") != source_file]

        for chunk in chunks:
            vector = embeddings.embed_query(chunk.page_content)
            self._records.append(
                {
                    "id": str(uuid.uuid4()),
                    "company": company,
                    "year": str(year),
                    "source_file": source_file,
                    "content": chunk.page_content,
                    "content_vector": vector,
                }
            )

        self._save()
        print(f"Stored {len(chunks)} chunks locally in {self.store_path}.")

    def search(
        self,
        query: str,
        embeddings=None,
        company: str | None = None,
        year: int | str | None = None,
        top_k: int = 20,
    ) -> list[SimpleNamespace]:
        """Retrieve top-k matching chunks using hybrid cosine + keyword scoring."""
        candidates = self._records
        if company:
            company_lower = company.strip().lower()
            candidates = [r for r in candidates if str(r.get("company", "")).lower() == company_lower]
        if year is not None and str(year).strip():
            year_str = str(year).strip()
            candidates = [r for r in candidates if str(r.get("year", "")).strip() == year_str]

        if not candidates:
            return []

        embedder = embeddings or LocalHashEmbeddings()
        q_tokens = set(_tokenize(query))
        q_vec = np.asarray(embedder.embed_query(query), dtype=np.float32)
        q_norm = float(np.linalg.norm(q_vec))

        scored: list[tuple[float, dict]] = []
        for rec in candidates:
            vec = np.asarray(rec.get("content_vector", []), dtype=np.float32)
            v_norm = float(np.linalg.norm(vec))
            if vec.shape == q_vec.shape and q_norm > 0 and v_norm > 0:
                cos_sim = float(np.dot(q_vec, vec) / (q_norm * v_norm))
            else:
                cos_sim = 0.0

            doc_tokens = set(_tokenize(rec.get("content", "")))
            overlap = len(q_tokens & doc_tokens) / max(len(q_tokens), 1)
            score = 0.65 * cos_sim + 0.35 * overlap
            scored.append((score, rec))

        scored.sort(key=lambda item: item[0], reverse=True)
        return [
            SimpleNamespace(
                page_content=rec["content"],
                metadata={
                    "company": rec.get("company", ""),
                    "year": rec.get("year", ""),
                    "source_file": rec.get("source_file", ""),
                    "score": round(float(score), 4),
                },
            )
            for score, rec in scored[:top_k]
        ]


class LocalRetriever:
    """Retriever wrapper matching AzureAISearchVectorStore Retriever.invoke()."""

    def __init__(self, store: LocalVectorStore, embeddings=None) -> None:
        self.store = store
        self.embeddings = embeddings or LocalHashEmbeddings()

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
