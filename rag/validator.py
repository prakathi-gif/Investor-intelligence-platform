import re

_NUMBER_RE = re.compile(r"\$?\s*\d[\d,]*(?:\.\d+)?%?")
_TOKEN_RE = re.compile(r"[a-z0-9]+")
_IGNORE_NUMBERS = frozenset({"2022", "2023", "2024", "2025", "2026", "1", "2", "3", "4", "5", "6", "7", "8", "9", "10"})


def _normalize_number(token: str) -> str:
    return re.sub(r"[\s$,%]", "", token)


def _strip_citations(text: str) -> str:
    return re.sub(r"【Source[^】]*】|\[Source[^\]]*\]", "", text or "")


def validate_answer(answer: str, docs: list) -> dict:
    """
    Validate whether numeric figures and key claims in the generated answer
    are grounded in the retrieved document chunks.
    """
    if not answer or not docs:
        return {
            "status": "unverified",
            "grounded_score": 0.0,
            "checked_numbers": 0,
            "supported_numbers": 0,
            "unsupported_numbers": [],
        }

    context_text = "\n".join(getattr(d, "page_content", "") or "" for d in docs)
    context_digits = {
        _normalize_number(m.group(0))
        for m in _NUMBER_RE.finditer(context_text)
    }

    cleaned_answer = _strip_citations(answer)
    raw_nums = [
        _normalize_number(m.group(0))
        for m in _NUMBER_RE.finditer(cleaned_answer)
    ]
    # Check meaningful multi-digit numbers / decimals (skip list indices & common years)
    answer_nums = [
        n for n in dict.fromkeys(raw_nums)
        if n and n not in _IGNORE_NUMBERS and (len(n) >= 3 or "." in n)
    ]

    supported = []
    unsupported = []
    for num in answer_nums:
        # Allow rounded billion display (e.g. 391.0 when 391035 is in context) or exact match
        matched = num in context_digits or any(
            num.rstrip("0").rstrip(".") in cd for cd in context_digits if len(cd) >= 4
        )
        if matched:
            supported.append(num)
        else:
            unsupported.append(num)

    # Also measure content-word overlap with context
    ans_words = {w for w in _TOKEN_RE.findall(cleaned_answer.lower()) if len(w) >= 4}
    ctx_words = set(_TOKEN_RE.findall(context_text.lower()))
    lexical_grounding = len(ans_words & ctx_words) / max(len(ans_words), 1)

    if answer_nums:
        num_score = len(supported) / len(answer_nums)
        grounded_score = round(0.7 * num_score + 0.3 * lexical_grounding, 3)
    else:
        grounded_score = round(lexical_grounding, 3)

    if grounded_score >= 0.75 and not unsupported:
        status = "verified"
    elif grounded_score >= 0.45:
        status = "partial"
    else:
        status = "unverified"

    return {
        "status": status,
        "grounded_score": grounded_score,
        "checked_numbers": len(answer_nums),
        "supported_numbers": len(supported),
        "unsupported_numbers": unsupported,
    }
