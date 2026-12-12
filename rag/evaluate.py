import json
import sys
import time
from pathlib import Path

import numpy as np

from llm.azure_openai import get_chat_model, get_openai_client, is_llm_configured
from rag.context_optimizer import optimize_context
from rag.reranker import rerank_documents
from rag.validator import validate_answer
from vectorstore import get_embeddings, get_retriever, get_vector_store

EVAL_REPORT_PATH = Path("data/eval_report.json")

BENCHMARK_SET = [
    {
        "company": "Apple",
        "year": 2024,
        "question": "What was Apple's total net sales (revenue) in fiscal 2024?",
        "expected_terms": ["391,035", "net sales"],
    },
    {
        "company": "Apple",
        "year": 2024,
        "question": "How much cash did Apple generate from operating activities in 2024?",
        "expected_terms": ["118,254", "operating activities"],
    },
    {
        "company": "Microsoft",
        "year": 2024,
        "question": "What were Microsoft's total revenue and operating income in FY 2024?",
        "expected_terms": ["245,122", "109,433"],
    },
    {
        "company": "Microsoft",
        "year": 2024,
        "question": "What were Microsoft's total assets and total liabilities as of June 30, 2024?",
        "expected_terms": ["512,163", "243,686"],
    },
    {
        "company": "Tesla",
        "year": 2024,
        "question": "What were Tesla's total revenues and net income in 2024?",
        "expected_terms": ["97,690", "7,153"],
    },
    {
        "company": "Tesla",
        "year": 2024,
        "question": "What were Tesla's total assets and total liabilities at December 31, 2024?",
        "expected_terms": ["122,070", "48,390"],
    },
    {
        "company": "Google",
        "year": 2024,
        "question": "What were Alphabet (Google)'s total revenues and net income in FY 2024?",
        "expected_terms": ["350,018", "100,118"],
    },
    {
        "company": "Google",
        "year": 2024,
        "question": "What were Alphabet (Google)'s total assets and total liabilities as of December 31, 2024?",
        "expected_terms": ["450,256", "125,172"],
    },
]


def _cosine_sim(a: list[float], b: list[float]) -> float:
    va = np.asarray(a, dtype=np.float32)
    vb = np.asarray(b, dtype=np.float32)
    na = float(np.linalg.norm(va))
    nb = float(np.linalg.norm(vb))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(va, vb) / (na * nb))


def run_evaluation(live_generation: bool = False) -> dict:
    """
    Evaluate RAG retrieval (Context Precision, Context Recall) and optionally
    LLM generation (Faithfulness, Answer Relevancy) across benchmark questions.
    """
    embeddings = get_embeddings()
    vs = get_vector_store()
    retriever = get_retriever(vs, embeddings=embeddings)

    # Evaluate only companies currently present in the vector store
    results: list[dict] = []
    for idx, case in enumerate(BENCHMARK_SET):
        candidates = retriever.invoke(
            query=case["question"],
            company=case["company"],
            year=case["year"],
            top_k=16,
        )
        if not candidates:
            continue

        reranked = rerank_documents(case["question"], candidates, top_n=6, company=case["company"])
        terms = [t.lower() for t in case["expected_terms"]]

        relevant_chunks = sum(
            1
            for doc in reranked
            if any(t in (doc.page_content or "").lower() for t in terms)
        )
        context_precision = relevant_chunks / max(len(reranked), 1)
        combined_text = "\n".join((d.page_content or "").lower() for d in reranked)
        matched_terms = sum(1 for t in terms if t in combined_text)
        context_recall = matched_terms / max(len(terms), 1)

        item = {
            "company": case["company"],
            "question": case["question"],
            "context_precision": round(context_precision, 3),
            "context_recall": round(context_recall, 3),
        }

        if live_generation and is_llm_configured():
            if idx > 0:
                time.sleep(2)
            context, used_docs = optimize_context(case["question"], reranked, max_chars=8000)
            client = get_openai_client()
            resp = client.chat.completions.create(
                model=get_chat_model(),
                messages=[
                    {
                        "role": "system",
                        "content": "Answer concisely using only the provided corporate report context.",
                    },
                    {
                        "role": "user",
                        "content": f"Context:\n{context}\n\nQuestion: {case['question']}",
                    },
                ],
            )
            answer = resp.choices[0].message.content or ""
            val = validate_answer(answer, used_docs)
            relevancy = _cosine_sim(
                embeddings.embed_query(case["question"]),
                embeddings.embed_query(answer),
            )
            item["faithfulness"] = val["grounded_score"]
            item["answer_relevancy"] = round(relevancy, 3)
            item["answer_preview"] = answer[:180]

        results.append(item)

    if not results:
        summary = {"evaluated_cases": 0, "results": []}
    else:
        summary = {
            "evaluated_cases": len(results),
            "avg_context_precision": round(sum(r["context_precision"] for r in results) / len(results), 3),
            "avg_context_recall": round(sum(r["context_recall"] for r in results) / len(results), 3),
            "results": results,
        }
        if live_generation and all("faithfulness" in r for r in results):
            summary["avg_faithfulness"] = round(sum(r["faithfulness"] for r in results) / len(results), 3)
            summary["avg_answer_relevancy"] = round(sum(r["answer_relevancy"] for r in results) / len(results), 3)

    EVAL_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    EVAL_REPORT_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    live = "--live" in sys.argv
    report = run_evaluation(live_generation=live)
    print(json.dumps(report, indent=2))
