"""DB clients + the OLTP→OLAP write path.

Event flow:  ingest → write_event_pg() [OLTP]  → mirror_to_clickhouse() [OLAP]
For the demo we batch into ClickHouse for speed.
"""
from __future__ import annotations
import json
from typing import Iterable

import clickhouse_connect
import psycopg

from .config import settings
from .events import Event


# ── ClickHouse ───────────────────────────────────────────────────────────────
def ch_client():
    return clickhouse_connect.get_client(
        host=settings.ch_host,
        port=settings.ch_port,
        username=settings.ch_user,
        password=settings.ch_password,
        database=settings.ch_database,
        secure=settings.ch_secure,
    )


CH_COLS = ["person_id", "camera_id", "ts", "activity", "location",
           "confidence", "is_fall", "caption", "embedding"]


def insert_clickhouse(events: Iterable[Event]) -> int:
    rows = [
        [e.person_id, e.camera_id, e.ts, e.activity, e.location,
         float(e.confidence), int(e.is_fall), e.caption,
         e.embedding or [0.0] * 512]
        for e in events
    ]
    if not rows:
        return 0
    client = ch_client()
    client.insert("events", rows, column_names=CH_COLS)
    return len(rows)


# ── Postgres (OLTP) ──────────────────────────────────────────────────────────
def pg_conn():
    return psycopg.connect(
        host=settings.pg_host, port=settings.pg_port,
        user=settings.pg_user, password=settings.pg_password,
        dbname=settings.pg_database,
        sslmode=settings.pg_sslmode,
    )


def insert_postgres(events: Iterable[Event]) -> int:
    rows = [
        (e.person_id, e.camera_id, e.ts, e.activity, e.location,
         float(e.confidence), json.dumps(e.bbox), e.caption, e.is_fall)
        for e in events
    ]
    if not rows:
        return 0
    with pg_conn() as conn, conn.cursor() as cur:
        cur.executemany(
            """INSERT INTO events
               (person_id, camera_id, ts, activity, location, confidence, bbox, caption, is_fall)
               VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s)""",
            rows,
        )
        conn.commit()
    return len(rows)


def write_events(events: list[Event]) -> None:
    """OLAP first (demo spine), best-effort OLTP mirror to Postgres."""
    insert_clickhouse(events)      # OLAP — source of truth for demo
    try:
        insert_postgres(events)    # OLTP — non-fatal if PG down
    except Exception as e:
        print(f"[db] PG mirror failed (non-fatal): {str(e)[:100]}")
