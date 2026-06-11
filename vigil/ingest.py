"""Ingest: turn video (dataset clips OR live webcam) into events in the DB.

Usage:
    python -m vigil.ingest --video data/urfd/fall-01.mp4 --location living_room
    python -m vigil.ingest --webcam                       # live demo
    python -m vigil.ingest --dir data/urfd --location living_room   # whole dataset

The dataset path is what makes us "grounded in real data" — run this over
UR Fall / Le2i / Toyota Smarthome clips to populate ClickHouse with REAL behavior.
"""
from __future__ import annotations
import argparse
import glob
import os

import cv2
from tqdm import tqdm

from . import cv as vcv
from .config import settings
from .db import write_events
from .alerts import maybe_alert

SAMPLE_EVERY = 5          # process every Nth frame (speed; ~6fps from 30fps)
BATCH = 64                # flush to DB in batches


def ingest_video(path: str, *, location: str = "unknown",
                 person_id: str | None = None, sample_every: int = SAMPLE_EVERY) -> int:
    cap = cv2.VideoCapture(path)
    batch, total, i = [], 0, 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % sample_every == 0:
            e = vcv.frame_to_event(frame, person_id=person_id, location=location)
            if e:
                batch.append(e)
                maybe_alert(e)
                if len(batch) >= BATCH:
                    write_events(batch); total += len(batch); batch = []
        i += 1
    if batch:
        write_events(batch); total += len(batch)
    cap.release()
    return total


def ingest_webcam(*, location: str = "living_room", person_id: str | None = None):
    """Live demo loop. Press 'q' to stop. Fires fall alerts in real time."""
    cap = cv2.VideoCapture(0)
    batch = []
    print("[vigil] webcam live — do something in frame. Fake a fall to trigger an alert. 'q' to quit.")
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % SAMPLE_EVERY == 0:
            e = vcv.frame_to_event(frame, person_id=person_id, location=location)
            if e:
                batch.append(e)
                if maybe_alert(e):
                    print(f"  ⚠️  ALERT: {e.activity} @ {e.ts:%H:%M:%S}")
                if len(batch) >= 8:
                    write_events(batch); batch = []
        cv2.imshow("Vigil — live", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
        i += 1
    if batch:
        write_events(batch)
    cap.release(); cv2.destroyAllWindows()


def main():
    ap = argparse.ArgumentParser(description="Vigil ingest")
    ap.add_argument("--video", help="single video file")
    ap.add_argument("--dir", help="directory of video clips")
    ap.add_argument("--webcam", action="store_true", help="live webcam demo")
    ap.add_argument("--location", default="living_room")
    ap.add_argument("--person", default=settings.person_id)
    args = ap.parse_args()

    if args.webcam:
        ingest_webcam(location=args.location, person_id=args.person)
    elif args.video:
        n = ingest_video(args.video, location=args.location, person_id=args.person)
        print(f"[vigil] {args.video}: {n} events")
    elif args.dir:
        clips = sorted(glob.glob(os.path.join(args.dir, "**/*.*"), recursive=True))
        clips = [c for c in clips if c.lower().endswith((".mp4", ".avi", ".mkv"))]
        total = 0
        for c in tqdm(clips, desc="clips"):
            total += ingest_video(c, location=args.location, person_id=args.person)
        print(f"[vigil] {len(clips)} clips → {total} events")
    else:
        ap.error("one of --video / --dir / --webcam required")


if __name__ == "__main__":
    main()
