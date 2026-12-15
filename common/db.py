"""Shared PostgreSQL connection helper (used by ETL, ML and API layers)."""
import os
from contextlib import contextmanager
from pathlib import Path

import psycopg2
import psycopg2.extras

ROOT = Path(__file__).resolve().parent.parent


def _load_env():
    """Tiny .env loader so no extra dependency is needed."""
    env_file = ROOT / ".env"
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())


_load_env()

DB_CONFIG = {
    "host": os.getenv("DB_HOST", "localhost"),
    "port": int(os.getenv("DB_PORT", "5432")),
    "dbname": os.getenv("DB_NAME", "churn_db"),
    "user": os.getenv("DB_USER", "churn_user"),
    "password": os.getenv("DB_PASSWORD", "churn_pass"),
}


def get_connection(**overrides):
    cfg = {**DB_CONFIG, **overrides}
    return psycopg2.connect(**cfg)


@contextmanager
def connection(**overrides):
    conn = get_connection(**overrides)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def read_df(conn, sql, params=None):
    """Run a SELECT on an open psycopg2 connection and return a pandas DataFrame."""
    import pandas as pd
    with conn.cursor() as cur:
        cur.execute(sql, params)
        cols = [d.name for d in cur.description]
        return pd.DataFrame(cur.fetchall(), columns=cols)


def fetch_all(sql, params=None):
    with connection() as conn, conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
        cur.execute(sql, params)
        return cur.fetchall()


def fetch_one(sql, params=None):
    rows = fetch_all(sql, params)
    return rows[0] if rows else None
