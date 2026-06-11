"""Seed synthetic raw events into vigil.events for demo (no CV pipeline needed).

Generates ~24h of realistic per-minute events for today + yesterday across
locations/activities. The materialized views auto-populate activity_daily +
location_hourly. Includes a fall event today for the alert demo.

    python scripts/seed_events.py
"""
import math
import pathlib
import sys
from datetime import datetime, timedelta, timezone

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from vigil.config import settings  # noqa: E402
from vigil.db import ch_client     # noqa: E402


# (hour_start, hour_end, location, activity)
SCHEDULE = [
    (0, 7,  "bedroom",     "in_bed"),
    (7, 8,  "bathroom",    "bathroom"),
    (8, 9,  "kitchen",     "eating"),
    (9, 12, "living_room", "sitting"),
    (12, 13, "kitchen",    "eating"),
    (13, 15, "living_room", "sitting"),
    (15, 16, "bathroom",   "bathroom"),
    (16, 18, "living_room", "walking"),
    (18, 19, "kitchen",    "eating"),
    (19, 22, "living_room", "sitting"),
    (22, 24, "bedroom",    "in_bed"),
]


def gen_day(person: str, day: datetime, fall: bool = False):
    rows = []
    for h_start, h_end, loc, act in SCHEDULE:
        for h in range(h_start, h_end):
            for m in range(0, 60, 2):  # event every 2 min
                ts = day.replace(hour=h, minute=m, second=0, microsecond=0)
                rows.append([person, "cam_1", ts, act, loc, 0.92, 0,
                             f"{act} in {loc}", [0.0] * 512])
    if fall:
        ts = day.replace(hour=14, minute=23, second=0, microsecond=0)
        rows.append([person, "cam_1", ts, "fall", "bathroom", 0.97, 1,
                     "person on floor, not moving", [0.0] * 512])
    return rows


def main():
    person = settings.person_id
    today = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
    yesterday = today - timedelta(days=1)

    rows = gen_day(person, yesterday) + gen_day(person, today, fall=True)

    ch_client().insert(
        "events", rows,
        column_names=["person_id", "camera_id", "ts", "activity", "location",
                      "confidence", "is_fall", "caption", "embedding"],
    )
    print(f"[seed] inserted {len(rows)} events for '{person}' (today + yesterday, incl. fall)")


if __name__ == "__main__":
    main()
