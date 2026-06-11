"""One-shot: create Postgres + ClickHouse schemas. Run after filling .env.

    python scripts/setup_db.py
"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from vigil.db import pg_conn, ch_client  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]


def run_postgres():
    sql = (ROOT / "sql" / "postgres_schema.sql").read_text()
    with pg_conn() as conn, conn.cursor() as cur:
        cur.execute(sql)
        conn.commit()
    print("[setup] Postgres schema applied")


def run_clickhouse():
    sql = (ROOT / "sql" / "clickhouse_schema.sql").read_text()
    client = ch_client()
    # ClickHouse client wants one statement at a time; split on ';' (skip comments/empties).
    for stmt in sql.split(";"):
        s = "\n".join(l for l in stmt.splitlines() if not l.strip().startswith("--")).strip()
        if s:
            client.command(s)
    print("[setup] ClickHouse schema applied")


if __name__ == "__main__":
    run_postgres()
    run_clickhouse()
    print("[setup] done")
