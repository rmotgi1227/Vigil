"""Notification dispatch — the Postgres side of the alert flow.

Flow on a fall:
  1. vigil.alerts._record_alert writes the incident to ClickHouse.
  2. dispatch_alert() reads notification_routes from Postgres for that resident
     + severity, ordered by priority.
  3. For each route we print the call/SMS/email and write a row to dispatch_log,
     so Hex can show "Notified Sarah (daughter) — call placed".

PG handles the relational identity (residents → caregivers → routes) and the
mutable audit trail. ClickHouse is never queried here.
"""
from __future__ import annotations
from datetime import datetime
from typing import NamedTuple

from .db import pg_conn


class DispatchRow(NamedTuple):
    caregiver_name: str
    relationship:   str
    phone:          str | None
    email:          str | None
    channel:        str
    priority:       int


ROUTES_SQL = """
SELECT c.full_name, c.relationship, c.phone, c.email, r.channel, r.priority
FROM   notification_routes r
JOIN   caregivers c USING (caregiver_id)
WHERE  r.resident_id = %s AND r.severity = %s
ORDER  BY r.priority
"""

INSERT_DISPATCH_SQL = """
INSERT INTO dispatch_log
       (resident_id, caregiver_id, severity, channel, ch_alert_ts)
SELECT %s, c.caregiver_id, %s, %s, %s
FROM   caregivers c
WHERE  c.full_name = %s
"""


def dispatch_alert(resident_id: str, severity: str, ch_alert_ts: datetime) -> list[DispatchRow]:
    """Resolve who to notify in Postgres, log dispatch, return rows for caller."""
    with pg_conn() as conn, conn.cursor() as cur:
        cur.execute(ROUTES_SQL, (resident_id, severity))
        rows = [DispatchRow(*r) for r in cur.fetchall()]
        for r in rows:
            cur.execute(
                INSERT_DISPATCH_SQL,
                (resident_id, severity, r.channel, ch_alert_ts, r.caregiver_name),
            )
        conn.commit()
    return rows


def format_dispatch(rows: list[DispatchRow]) -> list[str]:
    """One-line human summaries — for console + the CH follow-up message."""
    lines = []
    for r in rows:
        target = r.phone if r.channel in ("call", "sms") else r.email
        lines.append(
            f"→ {r.channel.upper():>5}  {r.caregiver_name} ({r.relationship})  {target}"
        )
    return lines
