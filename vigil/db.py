"""DB clients.

Split:
  ClickHouse — events, alerts, rollups (OLAP, time-series, vector search).
  Postgres   — residents, caregivers, notification routes, dispatch log (OLTP).

Events and alerts no longer mirror to PG; PG owns identity + routing only.
"""
from __future__ import annotations
from typing import Iterable

import clickhouse_connect
import psycopg

from .config import settings
from .events import Event


# ── ClickHouse (analytics spine) ─────────────────────────────────────────────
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
    ch_client().insert("events", rows, column_names=CH_COLS)
    return len(rows)


def write_events(events: list[Event]) -> None:
    """All event rows land in ClickHouse — the OLAP source of truth."""
    insert_clickhouse(events)


# ── Postgres (OLTP — identity + routing) ─────────────────────────────────────
def pg_conn():
    return psycopg.connect(
        host=settings.pg_host, port=settings.pg_port,
        user=settings.pg_user, password=settings.pg_password,
        dbname=settings.pg_database, sslmode=settings.pg_sslmode,
    )
