from typing import Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from llm.azure_openai import get_chat_model, get_openai_client, is_llm_configured
from vectorstore import get_retriever, get_vector_store

router = APIRouter()

MAX_CONTEXT_CHARS = 15000
MAX_HISTORY_TURNS = 6
MAX_TURN_CHARS = 400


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
    """Build deduplicated source citation records from retrieved document chunks."""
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
                "score": meta.get("score"),
                "excerpt": snippet + ("..." if len(text) > 220 else ""),
            }
        )
        if len(sources) >= 4:
            break
    return sources


@router.post("/chat")
async def chat(request: ChatRequest):
    try:
        vector_store = get_vector_store()
        retriever = get_retriever(vector_store)

        retrieval_query = _build_retrieval_query(request.question, request.history, request.company)

        if request.company and request.year:
            docs = retriever.invoke(
                query=retrieval_query,
                company=request.company,
                year=request.year,
                top_k=8,
            )
        else:
            docs = retriever.invoke(
                query=retrieval_query,
                company=request.company,
                top_k=8,
            )

        context_parts: list[str] = []
        total_chars = 0
        for idx, doc in enumerate(docs, start=1):
            text = (doc.page_content or "").strip()
            if not text:
                continue
            meta = getattr(doc, "metadata", None) or {}
            source_label = meta.get("source_file") or meta.get("company") or f"Chunk {idx}"
            tagged = f"[Source {idx}: {source_label}]\n{text}"
            remaining = MAX_CONTEXT_CHARS - total_chars
            if remaining <= 200:
                break
            if len(tagged) > remaining:
                tagged = tagged[:remaining]
            context_parts.append(tagged)
            total_chars += len(tagged)
        context = "\n\n".join(context_parts)
        sources = _format_sources(docs)

        if not is_llm_configured():
            if not docs:
                return {
                    "answer": (
                        "No indexed report chunks matched your query yet. Upload a PDF in the sidebar first. "
                        "To enable full AI answers, add a free GEMINI_API_KEY, GROQ_API_KEY, or OLLAMA_MODEL in .env."
                    ),
                    "sources": [],
                }
            excerpts = "\n\n---\n\n".join(doc.page_content[:500] for doc in docs[:3])
            return {
                "answer": (
                    "No LLM API key is configured yet, so here are the most relevant excerpts from your indexed reports:\n\n"
                    f"{excerpts}\n\n"
                    "(Tip: Add a free GEMINI_API_KEY, GROQ_API_KEY, or OLLAMA_MODEL to .env for synthesized AI answers.)"
                ),
                "sources": sources,
            }

        messages = [
            {
                "role": "system",
                "content": (
                    "You are an expert financial analyst. Answer using only the provided corporate report excerpts "
                    "and conversation context. When citing figures, reference the source filename if available. "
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

        client = get_openai_client()
        response = client.chat.completions.create(
            model=get_chat_model(),
            messages=messages,
        )
        answer = response.choices[0].message.content
        return {"answer": answer, "sources": sources}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
