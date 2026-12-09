import os
from pathlib import Path
from urllib.parse import quote

import psycopg2
from dotenv import load_dotenv
from sqlalchemy import create_engine, text

load_dotenv()

LOCAL_SQLITE_PATH = Path("data/investor_intelligence.db")


def _is_configured(value: str | None) -> bool:
    """Return True if an environment value is present and not a template placeholder."""
    return bool(value and not value.strip().startswith("your-"))


def is_postgres_configured() -> bool:
    """Return True when PostgreSQL credentials are configured and local DB is not forced."""
    if os.getenv("USE_LOCAL_DB", "").lower() in ("1", "true", "yes"):
        return False
    return all(
        _is_configured(os.getenv(key))
        for key in ("POSTGRES_HOST", "POSTGRES_PORT", "POSTGRES_DATABASE", "POSTGRES_USER", "POSTGRES_PASSWORD")
    )


def get_engine(database: str | None = None):
    """
    Create database connection (PostgreSQL when configured, otherwise local SQLite).

    Args:
        database: Database name. Defaults to POSTGRES_DATABASE from .env.
    """
    if not is_postgres_configured():
        LOCAL_SQLITE_PATH.parent.mkdir(parents=True, exist_ok=True)
        return create_engine(f"sqlite:///{LOCAL_SQLITE_PATH.as_posix()}")

    if database is None:
        database = os.getenv("POSTGRES_DATABASE")
    
    host = os.getenv("POSTGRES_HOST")
    port = os.getenv("POSTGRES_PORT")
    user = os.getenv("POSTGRES_USER")
    password = os.getenv("POSTGRES_PASSWORD")

    # URL-encode credentials to handle special characters (e.g., @ in password)
    encoded_user = quote(user, safe="")
    encoded_password = quote(password, safe="")

    connection_string = (
        f"postgresql+psycopg2://"
        f"{encoded_user}:{encoded_password}@{host}:{port}/{database}"
        "?sslmode=require"
    )

    return create_engine(connection_string)


def create_database() -> None:
    """
    Create the target database if it does not exist.

    Uses local SQLite automatically when PostgreSQL credentials are not configured.
    """
    if not is_postgres_configured():
        LOCAL_SQLITE_PATH.parent.mkdir(parents=True, exist_ok=True)
        print(f"Using local SQLite database at {LOCAL_SQLITE_PATH}.")
        return

    target_db = os.getenv("POSTGRES_DATABASE")
    host = os.getenv("POSTGRES_HOST")
    port = os.getenv("POSTGRES_PORT")
    user = os.getenv("POSTGRES_USER")
    password = os.getenv("POSTGRES_PASSWORD")
    
    try:
        # Connect to default 'postgres' database using psycopg2 directly
        conn = psycopg2.connect(
            host=host,
            port=port,
            database="postgres",
            user=user,
            password=password,
            sslmode="require"
        )
        # Enable autocommit mode before executing CREATE DATABASE
        conn.autocommit = True
        
        cursor = conn.cursor()
        try:
            # Check if database exists
            cursor.execute(
                "SELECT 1 FROM pg_database WHERE datname = %s",
                (target_db,)
            )
            
            if not cursor.fetchone():
                print(f"Database '{target_db}' does not exist. Creating...")
                cursor.execute(f"CREATE DATABASE {target_db}")
                print(f"Database '{target_db}' created successfully.")
            else:
                print(f"Database '{target_db}' already exists.")
        finally:
            cursor.close()
            conn.close()
    except Exception as exc:
        print(f"Failed to create database: {exc}")
        raise
