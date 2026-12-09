import re

from sqlalchemy import text

from database.postgres_sql import get_engine

_NUMERIC_KPI_FIELDS = (
    "revenue",
    "net_income",
    "operating_income",
    "cash_flow",
    "total_assets",
    "total_liabilities",
)
_NUM_STR_RE = re.compile(r"^\(?-?\$?\s*[\d,]+(?:\.\d+)?\s*[MmBb]?\)?$")


def format_financial_value(value) -> str | None:
    """Normalize numeric KPI values into uniform currency-in-millions format (e.g. $391,035M)."""
    if value is None:
        return None
    raw = str(value).strip()
    if not raw or raw.lower() in ("null", "none", "n/a"):
        return None
    if not _NUM_STR_RE.match(raw):
        return raw

    negative = raw.startswith("-") or (raw.startswith("(") and raw.endswith(")"))
    suffix = "B" if raw.upper().endswith("B") else "M"
    cleaned = re.sub(r"[^0-9.]", "", raw)
    if not cleaned:
        return raw

    num = float(cleaned)
    formatted_num = f"{int(round(num)):,}" if num.is_integer() else f"{num:,.2f}".rstrip("0").rstrip(".")
    sign = "-" if negative else ""
    return f"{sign}${formatted_num}{suffix}"


def get_metrics():
    engine = get_engine()

    query = """
    SELECT *
    FROM (
        SELECT *,
               ROW_NUMBER() OVER (
                   PARTITION BY company, year
                   ORDER BY created_at DESC
               ) AS rn
        FROM financial_metrics
    ) t
    WHERE rn = 1
    ORDER BY company
    """

    with engine.connect() as connection:
        result = connection.execute(text(query))
        rows = [dict(row._mapping) for row in result]

    for row in rows:
        for field in _NUMERIC_KPI_FIELDS:
            if field in row:
                row[field] = format_financial_value(row[field])

    return rows