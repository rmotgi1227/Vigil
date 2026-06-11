"""Alerting: fall (reactive) + anomaly (predictive).

Two-DB story:
  * ClickHouse owns the time-series of incidents (vigil.alerts).
  * Postgres owns who to call (caregivers, notification_routes) and the
    dispatch audit trail (dispatch_log). On every fired alert we resolve the
    routes from PG, log dispatches there, and write a follow-up CH row so the
    Hex feed reflects "Notified Sarah (daughter) via call".
"""
from __future__ import annotations
from datetime import datetime, timezone

from .config import settings
from .events import Event
from .db import ch_client
from .notify import dispatch_alert, format_dispatch


def _ch_insert_alert(person_id: str, kind: str, severity: str, message: str, ts: datetime):
    ch_client().insert(
        "alerts", [[person_id, ts, kind, severity, message]],
        column_names=["person_id", "ts", "kind", "severity", "message"],
    )


def _record_alert(person_id: str, kind: str, severity: str, message: str, ts: datetime):
    """Write the incident to CH, then resolve PG routes and dispatch."""
    _ch_insert_alert(person_id, kind, severity, message, ts)
    try:
        rows = dispatch_alert(person_id, severity, ts)
    except Exception as e:
        print(f"[alerts] PG route lookup failed (non-fatal): {e}")
        return
    if not rows:
        print(f"[alerts] no routes configured for {person_id}/{severity}")
        return
    for line in format_dispatch(rows):
        print(line)
    primary = rows[0]
    if len(rows) > 1:
        followup = (f"Notified {primary.caregiver_name} ({primary.relationship}) "
                    f"via {primary.channel} — +{len(rows) - 1} secondary")
    else:
        followup = (f"Notified {primary.caregiver_name} ({primary.relationship}) "
                    f"via {primary.channel}")
    _ch_insert_alert(person_id, kind, "notice", followup, datetime.now(timezone.utc))


def maybe_alert(e: Event) -> bool:
    """Reactive: fire on a confident fall OR sustained kneeling. Returns True if raised."""
    if e.is_fall and e.confidence >= settings.fall_conf_threshold:
        msg = f"Possible fall detected — {e.ts:%H:%M} in the {e.location}. Call her?"
        _record_alert(e.person_id, "fall", "alert", msg, e.ts)
        return True
    if e.activity == "kneeling_distress":
        msg = (f"Sustained kneeling on the floor — {e.ts:%H:%M} in the {e.location}. "
               f"Possible distress; check on her.")
        _record_alert(e.person_id, "distress", "notice", msg, e.ts)
        return True
    return False


# ── Predictive anomaly (the ambitious part) ──────────────────────────────────
ANOMALY_SQL = """
WITH base AS (
    SELECT activity, avg(minutes) AS mu, stddevPop(minutes) AS sd
    FROM activity_daily
    WHERE person_id = {person:String} AND day >= today() - 30 AND day < today()
    GROUP BY activity
),
today_act AS (
    SELECT activity, sum(minutes) AS mins
    FROM activity_daily
    WHERE person_id = {person:String} AND day = today()
    GROUP BY activity
)
SELECT t.activity, round(t.mins,1) AS today_min, round(b.mu,1) AS baseline_min,
       round((t.mins - b.mu) / nullIf(b.sd, 0), 2) AS z
FROM today_act t JOIN base b USING (activity)
WHERE abs(z) > 2
ORDER BY abs(z) DESC
"""


def check_anomalies(person_id: str | None = None) -> list[dict]:
    """Run the baseline-vs-today comparison in ClickHouse. Returns flagged activities."""
    person_id = person_id or settings.person_id
    rows = ch_client().query(ANOMALY_SQL, parameters={"person": person_id}).result_rows
    flagged = []
    for activity, today_min, baseline_min, z in rows:
        direction = "more" if z > 0 else "less"
        msg = (f"{activity}: {today_min} min today vs {baseline_min} min baseline "
               f"({direction} than usual, z={z})")
        _record_alert(person_id, "anomaly", "notice", msg,
                      datetime.now(timezone.utc))
        flagged.append({"activity": activity, "today": today_min,
                        "baseline": baseline_min, "z": z, "message": msg})
    return flagged
