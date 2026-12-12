import re

_WORD_RE = re.compile(r"[a-z0-9]+")
_NUMERIC_TOKEN_RE = re.compile(r"\$?\d[\d,]{2,}")
_STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "did", "do", "does",
    "for", "from", "had", "has", "have", "how", "in", "is", "it", "its",
    "of", "on", "or", "that", "the", "their", "they", "this", "to", "was",
    "were", "what", "when", "where", "which", "who", "why", "will", "with",
})
_FINANCIAL_QUERY_TERMS = frozenset({
    "revenue", "revenues", "sales", "income", "assets", "liabilities", "equity",
    "cash", "flow", "flows", "operating", "margin", "debt", "earnings",
})


def _terms(text: str) -> list[str]:
    normalized = re.sub(r"(?<=\d),(?=\d)", "", (text or "").lower())
    tokens = _WORD_RE.findall(normalized)
    filtered = [t for t in tokens if t not in _STOPWORDS]
    return filtered or tokens


def _bigrams(tokens: list[str]) -> set[tuple[str, str]]:
    return {(tokens[i], tokens[i + 1]) for i in range(len(tokens) - 1)}


def _table_metric_score(
    text: str,
    q_bigrams: set[tuple[str, str]],
    d_bigrams: set[tuple[str, str]],
    is_financial_query: bool,
) -> float:
    """Reward Markdown financial tables that contain exact multi-word query metrics."""
    if not is_financial_query:
        return 0.0
    pipe_count = text.count("|")
    has_numbers = bool(_NUMERIC_TOKEN_RE.search(text))
    if pipe_count < 6 or not has_numbers:
        return 0.0
    if q_bigrams and (q_bigrams & d_bigrams):
        matched_ratio = len(q_bigrams & d_bigrams) / len(q_bigrams)
        return min(1.0, 0.6 + 0.4 * matched_ratio)
    return 0.25


def _proximity_score(query_terms: list[str], doc_tokens: list[str]) -> float:
    """Score how tightly query terms cluster together in the document."""
    unique_q = list(dict.fromkeys(query_terms))
    if len(unique_q) < 2 or not doc_tokens:
        return 1.0 if unique_q and unique_q[0] in doc_tokens else 0.0

    positions: dict[str, list[int]] = {}
    q_set = set(unique_q)
    for idx, tok in enumerate(doc_tokens):
        if tok in q_set:
            positions.setdefault(tok, []).append(idx)

    found = [t for t in unique_q if t in positions]
    if len(found) < 2:
        return len(found) / max(len(unique_q), 1)

    # Minimum window span covering one occurrence of each matched query term
    best_span = len(doc_tokens)
    for anchor_pos in positions[found[0]]:
        nearest = [
            min(positions[t], key=lambda p: abs(p - anchor_pos))
            for t in found[1:]
        ]
        span = max([anchor_pos, *nearest]) - min([anchor_pos, *nearest]) + 1
        if span < best_span:
            best_span = span

    coverage = len(found) / len(unique_q)
    tightness = min(1.0, (len(found) * 4.0) / max(best_span, len(found)))
    return 0.6 * coverage + 0.4 * tightness


def rerank_documents(
    query: str,
    docs: list,
    top_n: int = 8,
    company: str | None = None,
) -> list:
    """
    Stage-2 cross-signal reranker over initial retrieval candidates.

    Combines normalized Stage-1 score with bigram overlap, financial table
    metric alignment, exact phrase match, and term proximity density.
    """
    if not docs:
        return []

    q_terms = _terms(query)
    if company and company.strip():
        company_terms = set(_terms(company))
        filtered_q = [t for t in q_terms if t not in company_terms]
        if filtered_q:
            q_terms = filtered_q

    q_bigrams = _bigrams(q_terms)
    q_phrase = " ".join(q_terms)
    q_numbers = {t for t in q_terms if t.isdigit() and len(t) >= 3}
    is_financial_query = bool(set(q_terms) & _FINANCIAL_QUERY_TERMS)

    raw_scores = [
        float((getattr(d, "metadata", None) or {}).get("score") or 0.0)
        for d in docs
    ]
    max_s = max(raw_scores) if raw_scores else 1.0
    min_s = min(raw_scores) if raw_scores else 0.0
    span_s = (max_s - min_s) if max_s > min_s else 1.0

    reranked: list[tuple[float, object]] = []
    for idx, doc in enumerate(docs):
        text = getattr(doc, "page_content", "") or ""
        d_terms = _terms(text)
        d_bigrams = _bigrams(d_terms)

        base_norm = (raw_scores[idx] - min_s) / span_s if max_s > min_s else 1.0
        bigram_overlap = (
            len(q_bigrams & d_bigrams) / len(q_bigrams)
            if q_bigrams
            else 0.0
        )
        prox = _proximity_score(q_terms, d_terms)
        phrase_bonus = 1.0 if q_phrase and q_phrase in " ".join(d_terms) else 0.0
        num_bonus = (
            len(q_numbers & set(d_terms)) / len(q_numbers)
            if q_numbers
            else 0.0
        )
        table_bonus = _table_metric_score(text, q_bigrams, d_bigrams, is_financial_query)

        final_score = (
            0.35 * base_norm
            + 0.20 * prox
            + 0.20 * bigram_overlap
            + 0.05 * phrase_bonus
            + 0.10 * num_bonus
            + 0.10 * table_bonus
        )

        meta = dict(getattr(doc, "metadata", None) or {})
        meta["rerank_score"] = round(float(final_score), 4)
        doc.metadata = meta
        reranked.append((final_score, doc))

    reranked.sort(key=lambda item: item[0], reverse=True)
    return [doc for _, doc in reranked[:top_n]]
