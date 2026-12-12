import json
import time
from collections import OrderedDict
from typing import Literal

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from database.monitoring import log_query
from llm.azure_openai import get_chat_model, get_openai_client, is_llm_configured
from rag.context_optimizer import optimize_context
from rag.reranker import rerank_documents
from rag.validator import validate_answer
from vectorstore import get_retriever, get_vector_store

router = APIRouter()

MAX_CONTEXT_CHARS = 15000
MAX_HISTORY_TURNS = 6
MAX_TURN_CHARS = 400
RESPONSE_CACHE_TTL_SECONDS = 600
RESPONSE_CACHE_MAX_SIZE = 128

_RESPONSE_CACHE: OrderedDict[tuple, tuple[float, dict]] = OrderedDict()


class ChatTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    question: str
    company: str | None = None
    year: int | None = None
    history: list[ChatTurn] = Field(default_factory=list)


def _build_retrieval_query(question: str, history: list[ChatTurn], company: str | None = None) -> str:
    """Enrich very short ambiguous follow-ups with prior context without overriding new topic terms."""
    words = question.split()
    if len(words) <= 4 and not company:
        prior_user_msgs = [t.content.strip() for t in history if t.role == "user" and t.content.strip()]
        if prior_user_msgs:
            return f"{prior_user_msgs[-1][:160]} {question}"
    return question


def _format_sources(docs: list) -> list[dict]:
    """Build deduplicated source citation records (including PDF page numbers) from chunks."""
    sources: list[dict] = []
    seen_excerpts: set[str] = set()
    for doc in docs:
        text = (getattr(doc, "page_content", "") or "").strip()
        if not text:
            continue
        snippet = " ".join(text.split())[:220]
        if snippet in seen_excerpts:
            continue
        seen_excerpts.add(snippet)

        meta = getattr(doc, "metadata", None) or {}
        sources.append(
            {
                "source_file": meta.get("source_file") or "Indexed Report",
                "company": meta.get("company") or "",
                "year": str(meta.get("year") or ""),
                "page_number": meta.get("page_number"),
                "score": meta.get("rerank_score") or meta.get("score"),
                "excerpt": snippet + ("..." if len(text) > 220 else ""),
            }
        )
        if len(sources) >= 4:
            break
    return sources


def _prepare_rag_context(request: ChatRequest):
    """Retrieve, rerank, and optimize context chunks for the user question."""
    vector_store = get_vector_store()
    retriever = get_retriever(vector_store)
    retrieval_query = _build_retrieval_query(request.question, request.history, request.company)

    candidates = retriever.invoke(
        query=retrieval_query,
        company=request.company,
        year=request.year if (request.company and request.year) else None,
        top_k=16,
    )
    reranked = rerank_documents(retrieval_query, candidates, top_n=8, company=request.company)
    context, used_docs = optimize_context(retrieval_query, reranked, max_chars=MAX_CONTEXT_CHARS)
    sources = _format_sources(used_docs)
    return context, used_docs, sources


def _build_messages(request: ChatRequest, context: str) -> list[dict]:
    messages = [
        {
            "role": "system",
            "content": (
                "You are an expert financial analyst. Answer using only the provided corporate report excerpts "
                "and conversation context. Cite the source filename and page number when available. "
                "If the context does not contain enough information, state that clearly."
            ),
        }
    ]
    for turn in request.history[-MAX_HISTORY_TURNS:]:
        trimmed = turn.content.strip()[:MAX_TURN_CHARS]
        if trimmed:
            messages.append({"role": turn.role, "content": trimmed})
    messages.append(
        {
            "role": "user",
            "content": f"Report Context:\n{context}\n\nQuestion: {request.question}",
        }
    )
    return messages


def _cache_key(request: ChatRequest) -> tuple:
    hist_key = tuple((t.role, t.content.strip()[:200]) for t in request.history[-MAX_HISTORY_TURNS:])
    return (
        request.question.strip().lower(),
        (request.company or "").strip().lower(),
        str(request.year or ""),
        hist_key,
    )


@router.post("/chat")
async def chat(request: ChatRequest):
    start_ts = time.perf_counter()
    try:
        key = _cache_key(request)
        now = time.time()
        if key in _RESPONSE_CACHE:
            cached_at, cached_payload = _RESPONSE_CACHE[key]
            if now - cached_at <= RESPONSE_CACHE_TTL_SECONDS:
                _RESPONSE_CACHE.move_to_end(key)
                latency_ms = int((time.perf_counter() - start_ts) * 1000)
                query_id = log_query(
                    question=request.question,
                    company=request.company,
                    year=request.year,
                    answer_preview=cached_payload["answer"],
                    latency_ms=latency_ms,
                    validation_status=cached_payload["validation"]["status"],
                    grounded_score=cached_payload["validation"]["grounded_score"],
                    sources_count=len(cached_payload["sources"]),
                )
                return {**cached_payload, "query_id": query_id, "cached": True, "latency_ms": latency_ms}
            del _RESPONSE_CACHE[key]

        context, used_docs, sources = _prepare_rag_context(request)

        if not is_llm_configured():
            latency_ms = int((time.perf_counter() - start_ts) * 1000)
            if not used_docs:
                answer = (
                    "No indexed report chunks matched your query yet. Upload a PDF in the sidebar first. "
                    "To enable full AI answers, add a free GEMINI_API_KEY, GROQ_API_KEY, or OLLAMA_MODEL in .env."
                )
                return {"answer": answer, "sources": [], "validation": validate_answer("", []), "latency_ms": latency_ms}
            excerpts = "\n\n---\n\n".join(doc.page_content[:500] for doc in used_docs[:3])
            answer = (
                "No LLM API key is configured yet, so here are the most relevant excerpts from your indexed reports:\n\n"
                f"{excerpts}\n\n"
                "(Tip: Add a free GEMINI_API_KEY, GROQ_API_KEY, or OLLAMA_MODEL to .env for synthesized AI answers.)"
            )
            validation = validate_answer(answer, used_docs)
            return {"answer": answer, "sources": sources, "validation": validation, "latency_ms": latency_ms}

        messages = _build_messages(request, context)
        client = get_openai_client()
        response = client.chat.completions.create(
            model=get_chat_model(),
            messages=messages,
        )
        answer = response.choices[0].message.content or ""
        validation = validate_answer(answer, used_docs)
        latency_ms = int((time.perf_counter() - start_ts) * 1000)

        payload = {"answer": answer, "sources": sources, "validation": validation}
        _RESPONSE_CACHE[key] = (time.time(), payload)
        if len(_RESPONSE_CACHE) > RESPONSE_CACHE_MAX_SIZE:
            _RESPONSE_CACHE.popitem(last=False)

        query_id = log_query(
            question=request.question,
            company=request.company,
            year=request.year,
            answer_preview=answer,
            latency_ms=latency_ms,
            validation_status=validation["status"],
            grounded_score=validation["grounded_score"],
            sources_count=len(sources),
        )
        return {**payload, "query_id": query_id, "cached": False, "latency_ms": latency_ms}
    except Exception as e:
        latency_ms = int((time.perf_counter() - start_ts) * 1000)
        log_query(
            question=request.question,
            company=request.company,
            year=request.year,
            latency_ms=latency_ms,
            error=str(e),
        )
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/chat/stream")
async def chat_stream(request: ChatRequest):
    """Stream LLM tokens as Server-Sent Events (SSE), followed by sources and validation metadata."""
    start_ts = time.perf_counter()
    context, used_docs, sources = _prepare_rag_context(request)

    def event_generator():
        if not is_llm_configured():
            msg = "No LLM API key configured."
            yield f"data: {json.dumps({'type': 'token', 'content': msg})}\n\n"
            yield f"data: {json.dumps({'type': 'done', 'sources': sources, 'validation': validate_answer(msg, used_docs)})}\n\n"
            return

        messages = _build_messages(request, context)
        client = get_openai_client()
        chunks: list[str] = []
        try:
            stream = client.chat.completions.create(
                model=get_chat_model(),
                messages=messages,
                stream=True,
            )
            for event in stream:
                delta = event.choices[0].delta.content if event.choices else None
                if delta:
                    chunks.append(delta)
                    yield f"data: {json.dumps({'type': 'token', 'content': delta})}\n\n"

            full_answer = "".join(chunks)
            validation = validate_answer(full_answer, used_docs)
            latency_ms = int((time.perf_counter() - start_ts) * 1000)
            query_id = log_query(
                question=request.question,
                company=request.company,
                year=request.year,
                answer_preview=full_answer,
                latency_ms=latency_ms,
                validation_status=validation["status"],
                grounded_score=validation["grounded_score"],
                sources_count=len(sources),
            )
            yield f"data: {json.dumps({'type': 'done', 'sources': sources, 'validation': validation, 'query_id': query_id, 'latency_ms': latency_ms})}\n\n"
        except Exception as exc:
            latency_ms = int((time.perf_counter() - start_ts) * 1000)
            log_query(
                question=request.question,
                company=request.company,
                year=request.year,
                latency_ms=latency_ms,
                error=str(exc),
            )
            yield f"data: {json.dumps({'type': 'error', 'detail': str(exc)})}\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")
