"""
Creates the application role + database and applies db/schema.sql.

Needed only for a *local* PostgreSQL installation. With Docker
(docker compose up -d) the container creates the role/database and runs
schema.sql automatically, so this script can be skipped.

Usage:
    python db/setup_db.py --superuser postgres --superpassword postgres
"""
import argparse
import sys
from pathlib import Path

import psycopg2
from psycopg2 import sql

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common.db import DB_CONFIG  # noqa: E402

SCHEMA = Path(__file__).resolve().parent / "schema.sql"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--superuser", default="postgres")
    ap.add_argument("--superpassword", default="postgres")
    args = ap.parse_args()

    admin = psycopg2.connect(host=DB_CONFIG["host"], port=DB_CONFIG["port"],
                             dbname="postgres", user=args.superuser,
                             password=args.superpassword)
    admin.autocommit = True
    cur = admin.cursor()

    cur.execute("SELECT 1 FROM pg_roles WHERE rolname = %s", (DB_CONFIG["user"],))
    if not cur.fetchone():
        cur.execute(sql.SQL("CREATE ROLE {} LOGIN PASSWORD %s").format(
            sql.Identifier(DB_CONFIG["user"])), (DB_CONFIG["password"],))
        print(f"role {DB_CONFIG['user']} created")

    cur.execute("SELECT 1 FROM pg_database WHERE datname = %s", (DB_CONFIG["dbname"],))
    if not cur.fetchone():
        cur.execute(sql.SQL("CREATE DATABASE {} OWNER {}").format(
            sql.Identifier(DB_CONFIG["dbname"]), sql.Identifier(DB_CONFIG["user"])))
        print(f"database {DB_CONFIG['dbname']} created")
    admin.close()

    conn = psycopg2.connect(**DB_CONFIG)
    with conn, conn.cursor() as c:
        c.execute(SCHEMA.read_text(encoding="utf-8"))
    conn.close()
    print("schema.sql applied")


if __name__ == "__main__":
    main()
