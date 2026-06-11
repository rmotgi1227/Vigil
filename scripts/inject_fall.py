#!/usr/bin/env python3
"""Terminal 2 — injects a fake fall event into Postgres + ClickHouse."""
import json
from datetime import datetime, timezone
import psycopg
import clickhouse_connect

ts = datetime.now(timezone.utc)

PERSON_ID  = "eleanor"
CAMERA_ID  = "demo-cam-1"
LOCATION   = "living_room"
CONFIDENCE = 0.92
CAPTION    = "Person has fallen on the floor"
EMBEDDING  = [0.0] * 512   # zeroed — no CLIP on a synthetic event

# ── Postgres ──────────────────────────────────────────────────
print("Inserting into Postgres...")
pg = psycopg.connect(
    host="vigil-postgres-39fba227.pgsg2bqy46ea5jvez96drbxqbs.c0.us-east-1.aws.pg.clickhouse.cloud",
    port=5432,
    user="postgres",
    password="_s_TTzMUytR1lgJnXtN9",
    dbname="postgres",
    sslmode="require",
)
with pg:
    pg.execute("""
        INSERT INTO events
            (person_id, camera_id, ts, activity, location, confidence, caption, is_fall)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
    """, (PERSON_ID, CAMERA_ID, ts, "fall", LOCATION, CONFIDENCE, CAPTION, True))
print("✅ Postgres — inserted (notify_fall trigger should have fired)\n")

# ── ClickHouse ───────────────────────────────────────────────
print("Inserting into ClickHouse (vigil.events)...")
ch = clickhouse_connect.get_client(
    host="pfbe7aqco1.us-east-1.aws.clickhouse.cloud",
    port=8443,
    username="default",
    password="0OcHu0BUenr_P",
    database="vigil",
    secure=True,
)
ch.insert(
    "events",
    [[PERSON_ID, CAMERA_ID, ts, "fall", LOCATION, CONFIDENCE, True, CAPTION, EMBEDDING]],
    column_names=["person_id", "camera_id", "ts", "activity", "location",
                  "confidence", "is_fall", "caption", "embedding"],
)
print("✅ ClickHouse — inserted\n")

# ── Verify ────────────────────────────────────────────────────
result = ch.query("SELECT count() FROM vigil.events WHERE is_fall = 1")
print(f"ClickHouse fall count: {result.first_row[0]}")
