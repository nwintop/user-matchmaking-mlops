"""Database access: PostgreSQL when DB_HOST is set, otherwise SQLite."""
import os
import sqlite3
from contextlib import contextmanager


def using_postgres():
    return bool(os.getenv("DB_HOST"))


def sql(query):
    """Translate SQLite-style placeholders for PostgreSQL."""
    return query.replace("?", "%s") if using_postgres() else query


@contextmanager
def connect(sqlite_path=None):
    """Yield a connection that commits on success and is always closed."""
    if using_postgres():
        import psycopg

        with psycopg.connect(
            host=os.environ["DB_HOST"],
            port=os.getenv("DB_PORT", "5432"),
            dbname=os.getenv("DB_NAME", "matchmaking"),
            user=os.getenv("DB_USER", "matchmaking"),
            password=os.getenv("DB_PASSWORD"),
            connect_timeout=5,
        ) as conn:
            yield conn
        return

    path = sqlite_path or os.getenv("PREDICTION_DB_PATH", "data/predictions.db")
    conn = sqlite3.connect(path)
    try:
        with conn:
            yield conn
    finally:
        conn.close()
