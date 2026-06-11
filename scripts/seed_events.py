"""Seed synthetic raw events into vigil.events for demo (no CV pipeline needed).

Generates ~24h of realistic per-minute events for today + yesterday across
locations/activities. The materialized views auto-populate activity_daily +
location_hourly. Includes a fall event today for the alert demo.

Embeddings: each (activity, location) pair gets a rich caption that is encoded
once with CLIP ViT-B-32 text encoder and reused for every event in that slot.
This makes the agent's semantic_search() actually return meaningful neighbors
("show me when she seemed confused", "person on floor", ...) instead of ranking
against zero vectors.

    python scripts/seed_events.py
"""
import pathlib
import sys
from datetime import datetime, timedelta, timezone

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from vigil.config import settings  # noqa: E402
from vigil.db import ch_client     # noqa: E402


# (hour_start, hour_end, location, activity, caption)
SCHEDULE = [
    (0,  7,  "bedroom",     "in_bed",
     "elderly woman asleep in bed under blankets, bedroom at night"),
    (7,  8,  "bathroom",    "bathroom",
     "elderly woman in the bathroom at the sink, morning routine"),
    (8,  9,  "kitchen",     "eating",
     "elderly woman eating breakfast at the kitchen table"),
    (9,  12, "living_room", "sitting",
     "elderly woman sitting on the couch in the living room, calm"),
    (12, 13, "kitchen",     "eating",
     "elderly woman eating lunch at the kitchen table"),
    (13, 15, "living_room", "sitting",
     "elderly woman sitting on the couch reading, living room"),
    (15, 16, "bathroom",    "bathroom",
     "elderly woman in the bathroom, afternoon visit"),
    (16, 18, "living_room", "walking",
     "elderly woman walking slowly across the living room"),
    (18, 19, "kitchen",     "eating",
     "elderly woman eating dinner at the kitchen table"),
    (19, 22, "living_room", "sitting",
     "elderly woman sitting on the couch watching television in the evening"),
    (22, 24, "bedroom",     "in_bed",
     "elderly woman in bed at night, lights off"),
]

FALL_CAPTION = "person on floor, not moving, fallen in the bathroom"


def build_text_embeddings(captions: list[str]) -> dict[str, list[float]]:
    """Encode each unique caption once with CLIP text encoder."""
    import open_clip
    import torch
    from vigil.cv import _get_clip

    model, _ = _get_clip()
    tokenizer = open_clip.get_tokenizer("ViT-B-32")
    out: dict[str, list[float]] = {}
    with torch.no_grad():
        for cap in captions:
            t = model.encode_text(tokenizer([cap]))
            t = (t / t.norm(dim=-1, keepdim=True))[0].tolist()
            out[cap] = t
    return out


def gen_day(person: str, day: datetime, emb: dict[str, list[float]], fall: bool = False):
    rows = []
    for h_start, h_end, loc, act, caption in SCHEDULE:
        vec = emb[caption]
        for h in range(h_start, h_end):
            for m in range(0, 60, 2):  # event every 2 min
                ts = day.replace(hour=h, minute=m, second=0, microsecond=0)
                rows.append([person, "cam_1", ts, act, loc, 0.92, 0,
                             caption, vec])
    if fall:
        ts = day.replace(hour=14, minute=23, second=0, microsecond=0)
        rows.append([person, "cam_1", ts, "fall", "bathroom", 0.97, 1,
                     FALL_CAPTION, emb[FALL_CAPTION]])
    return rows


def main():
    person = settings.person_id
    today = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
    yesterday = today - timedelta(days=1)

    captions = list({c for *_, c in SCHEDULE}) + [FALL_CAPTION]
    print(f"[seed] embedding {len(captions)} unique captions with CLIP ViT-B-32...")
    emb = build_text_embeddings(captions)

    rows = gen_day(person, yesterday, emb) + gen_day(person, today, emb, fall=True)

    ch_client().insert(
        "events", rows,
        column_names=["person_id", "camera_id", "ts", "activity", "location",
                      "confidence", "is_fall", "caption", "embedding"],
    )
    print(f"[seed] inserted {len(rows)} events for '{person}' (today + yesterday, incl. fall)")
    print(f"[seed] semantic_search demo queries to try:")
    print(f"       - 'person on floor'           → fall event")
    print(f"       - 'woman eating at the table' → meal events")
    print(f"       - 'asleep in bed at night'    → in_bed events")


if __name__ == "__main__":
    main()
