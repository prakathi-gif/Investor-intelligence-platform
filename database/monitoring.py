from sqlalchemy import text

from database.postgres_sql import get_engine


def ensure_monitoring_tables() -> None:
    """Create query_logs and ingested_files tables if they do not exist."""
    engine = get_engine()
    id_col = (
        "id INTEGER PRIMARY KEY AUTOINCREMENT"
        if engine.dialect.name == "sqlite"
        else "id SERIAL PRIMARY KEY"
    )
    with engine.begin() as conn:
        conn.execute(
            text(
                f"""
                CREATE TABLE IF NOT EXISTS query_logs (
                    {id_col},
                    question TEXT NOT NULL,
                    company VARCHAR(100),
                    year VARCHAR(10),
                    answer_preview TEXT,
                    latency_ms INTEGER,
                    validation_status VARCHAR(20),
                    grounded_score REAL,
                    sources_count INTEGER DEFAULT 0,
                    error TEXT,
                    feedback VARCHAR(16),
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
                """
            )
        )
        conn.execute(
            text(
                f"""
                CREATE TABLE IF NOT EXISTS ingested_files (
                    {id_col},
                    file_name VARCHAR(255) UNIQUE NOT NULL,
                    sha256 VARCHAR(64) NOT NULL,
                    chunks_count INTEGER DEFAULT 0,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
                """
            )
        )


def log_query(
    question: str,
    company: str | None = None,
    year: int | str | None = None,
    answer_preview: str | None = None,
    latency_ms: int = 0,
    validation_status: str | None = None,
    grounded_score: float | None = None,
    sources_count: int = 0,
    error: str | None = None,
) -> int | None:
    """Persist a chat query log entry and return its row id."""
    ensure_monitoring_tables()
    engine = get_engine()
    with engine.begin() as conn:
        result = conn.execute(
            text(
                """
                INSERT INTO query_logs (
                    question, company, year, answer_preview, latency_ms,
                    validation_status, grounded_score, sources_count, error
                ) VALUES (
                    :question, :company, :year, :answer_preview, :latency_ms,
                    :validation_status, :grounded_score, :sources_count, :error
                )
                """
            ),
            {
                "question": question,
                "company": company or "",
                "year": str(year) if year else "",
                "answer_preview": (answer_preview or "")[:300],
                "latency_ms": int(latency_ms),
                "validation_status": validation_status or "unknown",
                "grounded_score": grounded_score,
                "sources_count": int(sources_count),
                "error": error,
            },
        )
        return getattr(result, "lastrowid", None)


def record_feedback(query_id: int, feedback: str) -> bool:
    """Attach user feedback ('up' or 'down') to a logged query."""
    ensure_monitoring_tables()
    engine = get_engine()
    with engine.begin() as conn:
        res = conn.execute(
            text("UPDATE query_logs SET feedback = :fb WHERE id = :qid"),
            {"fb": feedback, "qid": query_id},
        )
        return res.rowcount > 0


def get_monitoring_summary(limit: int = 20) -> dict:
    """Return aggregate query metrics and recent logs."""
    ensure_monitoring_tables()
    engine = get_engine()
    with engine.connect() as conn:
        stats_row = conn.execute(
            text(
                """
                SELECT
                    COUNT(*) AS total_queries,
                    COALESCE(AVG(latency_ms), 0) AS avg_latency_ms,
                    COALESCE(AVG(grounded_score), 0) AS avg_grounded_score,
                    SUM(CASE WHEN error IS NOT NULL AND error != '' THEN 1 ELSE 0 END) AS error_count,
                    SUM(CASE WHEN feedback = 'up' THEN 1 ELSE 0 END) AS thumbs_up,
                    SUM(CASE WHEN feedback = 'down' THEN 1 ELSE 0 END) AS thumbs_down
                FROM query_logs
                """
            )
        ).mappings().first()

        recent = conn.execute(
            text(
                """
                SELECT id, question, company, latency_ms, validation_status,
                       grounded_score, sources_count, feedback, error, created_at
                FROM query_logs
                ORDER BY id DESC
                LIMIT :limit
                """
            ),
            {"limit": limit},
        ).mappings().all()

        synced = conn.execute(
            text("SELECT file_name, sha256, chunks_count, updated_at FROM ingested_files ORDER BY file_name")
        ).mappings().all()

    return {
        "total_queries": int(stats_row["total_queries"] or 0),
        "avg_latency_ms": round(float(stats_row["avg_latency_ms"] or 0), 1),
        "avg_grounded_score": round(float(stats_row["avg_grounded_score"] or 0), 3),
        "error_count": int(stats_row["error_count"] or 0),
        "thumbs_up": int(stats_row["thumbs_up"] or 0),
        "thumbs_down": int(stats_row["thumbs_down"] or 0),
        "recent_queries": [dict(r) for r in recent],
        "tracked_files": [dict(f) for f in synced],
    }


def get_tracked_file_hashes() -> dict[str, str]:
    """Return {file_name: sha256} for previously ingested files."""
    ensure_monitoring_tables()
    engine = get_engine()
    with engine.connect() as conn:
        rows = conn.execute(text("SELECT file_name, sha256 FROM ingested_files")).all()
    return {r[0]: r[1] for r in rows}


def upsert_tracked_file(file_name: str, sha256: str, chunks_count: int) -> None:
    """Record or update SHA-256 hash of an ingested PDF file."""
    ensure_monitoring_tables()
    engine = get_engine()
    with engine.begin() as conn:
        conn.execute(text("DELETE FROM ingested_files WHERE file_name = :fn"), {"fn": file_name})
        conn.execute(
            text(
                """
                INSERT INTO ingested_files (file_name, sha256, chunks_count)
                VALUES (:fn, :sha, :cnt)
                """
            ),
            {"fn": file_name, "sha": sha256, "cnt": int(chunks_count)},
        )
