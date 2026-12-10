"""Vectorstore package initializer and backend factory helpers."""

import os

from dotenv import load_dotenv

from vectorstore.azure_ai_search import AzureAISearchVectorStore, Retriever
from vectorstore.local_store import (
    LocalHashEmbeddings,
    LocalRetriever,
    LocalVectorStore,
    is_azure_search_configured,
    is_configured,
)
from vectorstore.sqlite_store import SQLiteRetriever, SQLiteVectorStore

load_dotenv()

__all__ = [
    "azure_ai_search",
    "get_embeddings",
    "get_retriever",
    "get_vector_store",
]


def _is_azure_openai_embeddings_configured() -> bool:
    if os.getenv("USE_LOCAL_EMBEDDINGS", "").lower() in ("1", "true", "yes"):
        return False
    return all(
        is_configured(os.getenv(key))
        for key in (
            "AZURE_OPENAI_ENDPOINT",
            "AZURE_OPENAI_API_KEY",
            "AZURE_OPENAI_API_VERSION",
            "AZURE_OPENAI_EMBEDDING_DEPLOYMENT",
        )
    )


def _is_ollama_embeddings_configured() -> bool:
    if os.getenv("USE_LOCAL_EMBEDDINGS", "").lower() in ("1", "true", "yes"):
        return False
    return is_configured(os.getenv("OLLAMA_EMBEDDING_MODEL"))


def _is_gemini_embeddings_configured() -> bool:
    if os.getenv("USE_LOCAL_EMBEDDINGS", "").lower() in ("1", "true", "yes"):
        return False
    return is_configured(os.getenv("GEMINI_API_KEY")) and is_configured(
        os.getenv("GEMINI_EMBEDDING_MODEL")
    )


def get_embeddings():
    """Return Azure, Ollama, Gemini, or fallback local hash embeddings based on .env config."""
    load_dotenv(override=True)
    if os.getenv("USE_LOCAL_EMBEDDINGS", "").lower() in ("1", "true", "yes"):
        return LocalHashEmbeddings()

    preferred = (os.getenv("EMBEDDING_PROVIDER") or "").strip().lower()

    if _is_azure_openai_embeddings_configured() and preferred in ("", "azure"):
        from langchain_openai import AzureOpenAIEmbeddings

        return AzureOpenAIEmbeddings(
            model=os.getenv("AZURE_OPENAI_EMBEDDING_DEPLOYMENT"),
            azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
            api_key=os.getenv("AZURE_OPENAI_API_KEY"),
            api_version=os.getenv("AZURE_OPENAI_API_VERSION"),
        )

    if _is_ollama_embeddings_configured() and preferred in ("", "ollama"):
        from langchain_openai import OpenAIEmbeddings

        return OpenAIEmbeddings(
            model=os.getenv("OLLAMA_EMBEDDING_MODEL", "nomic-embed-text"),
            base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1"),
            api_key="ollama",
            check_embedding_ctx_length=False,
            chunk_size=64,
            skip_empty=True,
        )

    if (preferred == "gemini" and is_configured(os.getenv("GEMINI_API_KEY"))) or _is_gemini_embeddings_configured():
        from langchain_openai import OpenAIEmbeddings

        return OpenAIEmbeddings(
            model=os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001"),
            base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
            api_key=os.getenv("GEMINI_API_KEY"),
            check_embedding_ctx_length=False,
            chunk_size=16,
            skip_empty=True,
            max_retries=5,
            retry_min_seconds=5,
            retry_max_seconds=30,
        )

    return LocalHashEmbeddings()


def get_vector_store():
    """Return AzureAISearchVectorStore when configured, otherwise indexed SQLiteVectorStore."""
    if is_azure_search_configured():
        return AzureAISearchVectorStore(
            endpoint=os.getenv("AZURE_SEARCH_ENDPOINT"),
            api_key=os.getenv("AZURE_SEARCH_API_KEY"),
            index_name=os.getenv("AZURE_SEARCH_INDEX_NAME"),
        )
    return SQLiteVectorStore()


def get_retriever(vector_store, embeddings=None):
    """Return the matching Retriever for Azure AI Search, SQLiteVectorStore, or LocalVectorStore."""
    if isinstance(vector_store, SQLiteVectorStore):
        return SQLiteRetriever(vector_store, embeddings=embeddings or get_embeddings())
    if isinstance(vector_store, LocalVectorStore):
        return LocalRetriever(vector_store, embeddings=embeddings or get_embeddings())
    return Retriever(vector_store.client)
