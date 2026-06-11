"""Seed a 30-day behavioral BASELINE so the anomaly demo has something to compare against.

Generates plausible daily activity minutes for the resident, then bends the
LAST day to create a clear anomaly (e.g. bathroom time way up) — the slide that
sells "behavioral drift predicts a hospitalization."

    python scripts/seed_baseline.py

NOTE: this is synthetic baseline scaffolding for the demo. For the "grounded in
real data" claim, also ingest real dataset clips via `python -m vigil.ingest --dir`.
The pitch: real events prove the pipeline; the seeded baseline shows the math.
"""
import math
import pathlib
import sys
from datetime import date, timedelta

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from vigil.config import settings          # noqa: E402
from vigil.db import ch_client             # noqa: E402


# deterministic "noise" without random (keeps demo reproducible)
def wiggle(seed: int, scale: float) -> float:
    return (math.sin(seed * 12.9898) * 43758.5453 % 1.0 - 0.5) * 2 * scale


NORMAL = {           # typical minutes/day
    "in_bed": 480, "sitting": 300, "walking": 120,
    "eating": 90, "bathroom": 40,
}


def main():
    person = settings.person_id
    rows = []
    today = date.today()
    for d in range(30, 0, -1):
        day = today - timedelta(days=d)
        for act, base in NORMAL.items():
            mins = max(0.0, base + wiggle(d * 7 + hash(act) % 100, base * 0.1))
            rows.append([person, day, act, mins])

    # today: inject anomalies — bathroom 2.5x (UTI signal), in_bed 0.7x (restless night)
    MULTIPLIERS = {"bathroom": 2.5, "in_bed": 0.7}
    for act, base in NORMAL.items():
        mins = base * MULTIPLIERS.get(act, 1.0)
        rows.append([person, today, act, mins])

    ch_client().insert(
        "activity_daily", rows,
        column_names=["person_id", "day", "activity", "minutes"],
    )
    print(f"[seed] inserted {len(rows)} baseline rows for '{person}' "
          f"(incl. today's bathroom anomaly)")


if __name__ == "__main__":
    main()
