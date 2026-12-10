import re

_WORD_RE = re.compile(r"[a-z0-9]+")
_LINE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")


def _normalize_line(line: str) -> str:
    return " ".join(line.lower().split())


def _prune_chunk_text(text: str, query_terms: set[str], budget: int) -> str:
    """Keep Markdown tables and query-relevant sentences within the character budget."""
    if len(text) <= budget:
        return text

    lines = [ln.strip() for ln in _LINE_SPLIT_RE.split(text) if ln.strip()]
    if len(lines) <= 2:
        return text[:budget]

    scored: list[tuple[int, float, str]] = []
    for idx, ln in enumerate(lines):
        # Preserve table rows, headers, and numeric rows with a boost
        is_table_or_num = "|" in ln or bool(re.search(r"\$?\d[\d,]{2,}", ln))
        tokens = set(_WORD_RE.findall(ln.lower()))
        overlap = len(tokens & query_terms) / max(len(query_terms), 1) if query_terms else 0.0
        priority = overlap + (0.35 if is_table_or_num else 0.0) + (0.15 if idx < 2 else 0.0)
        scored.append((idx, priority, ln))

    # Select highest-priority lines up to budget, then restore original order
    selected_indices: set[int] = set()
    used = 0
    for idx, _, ln in sorted(scored, key=lambda x: x[1], reverse=True):
        if used + len(ln) + 1 <= budget:
            selected_indices.add(idx)
            used += len(ln) + 1

    if not selected_indices:
        return text[:budget]
    return "\n".join(lines[i] for i in sorted(selected_indices))


def optimize_context(
    query: str,
    docs: list,
    max_chars: int = 15000,
) -> tuple[str, list]:
    """
    Deduplicate overlapping lines across chunks and prune context to fit max_chars.

    Returns (formatted_context_string, used_docs).
    """
    query_terms = set(_WORD_RE.findall((query or "").lower()))
    seen_lines: set[str] = set()
    context_parts: list[str] = []
    used_docs: list = []
    total_chars = 0

    for idx, doc in enumerate(docs, start=1):
        raw_text = (getattr(doc, "page_content", "") or "").strip()
        if not raw_text:
            continue

        # Remove duplicate lines/sentences already included from earlier overlapping chunks
        unique_lines: list[str] = []
        for ln in raw_text.splitlines():
            norm = _normalize_line(ln)
            if not norm:
                continue
            if len(norm) > 35 and norm in seen_lines:
                continue
            seen_lines.add(norm)
            unique_lines.append(ln)

        cleaned_text = "\n".join(unique_lines).strip()
        if not cleaned_text:
            continue

        meta = getattr(doc, "metadata", None) or {}
        source_file = meta.get("source_file") or meta.get("company") or f"Chunk {idx}"
        page_num = meta.get("page_number")
        page_tag = f" p.{page_num}" if page_num else ""
        header = f"[Source {idx}: {source_file}{page_tag}]\n"

        remaining = max_chars - total_chars - len(header)
        if remaining <= 200:
            break

        pruned = _prune_chunk_text(cleaned_text, query_terms, remaining)
        tagged = f"{header}{pruned}"
        context_parts.append(tagged)
        used_docs.append(doc)
        total_chars += len(tagged)

    return "\n\n".join(context_parts), used_docs
