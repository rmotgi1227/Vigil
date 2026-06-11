"""Ingest: turn video (dataset clips OR live webcam) into events in the DB.

Both paths drive the same `VisionStream`, so the temporal fall detector behaves
identically on real datasets and on the live demo.

Usage:
    python -m vigil.ingest --video data/urfd/fall-01.mp4 --location living_room
    python -m vigil.ingest --webcam                                # live demo
    python -m vigil.ingest --dir data/urfd --location living_room  # whole dataset

Timestamps:
  - video  → derived from the clip's own position (so fall timing is correct
             regardless of how fast we process frames)
  - webcam → time.monotonic()
"""
from __future__ import annotations
import argparse
import glob
import os
import time

import cv2
from tqdm import tqdm

import json
import pathlib

from .config import settings
from .cv import VisionStream
from .db import write_events
from .alerts import maybe_alert

SAMPLE_EVERY = 3          # process every Nth frame (speed)
BATCH = 64


def ingest_video(path: str, *, location: str = "living_room",
                 person_id: str | None = None, sample_every: int = SAMPLE_EVERY,
                 caption: str | None = None) -> int:
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    stream = VisionStream(person_id=person_id, location=location)
    batch, total, i = [], 0, 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % sample_every == 0:
            ts = (cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0) or (i / fps)
            ev, _ = stream.process(frame, ts)
            if ev:
                if caption:
                    ev.caption = caption
                batch.append(ev)
                maybe_alert(ev)
                if len(batch) >= BATCH:
                    write_events(batch); total += len(batch); batch = []
        i += 1
    if batch:
        write_events(batch); total += len(batch)
    cap.release()
    return total


def ingest_webcam(*, location: str = "living_room", person_id: str | None = None):
    """Live loop. Press 'q' to stop. Fires fall alerts in real time.

    For threshold TUNING with a skeleton overlay, use scripts/live_fall_test.py
    instead — this one writes to the DB for the real demo.
    """
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    stream = VisionStream(person_id=person_id, location=location, embed_every=60)
    batch, i = [], 0
    WEBCAM_SAMPLE = 5
    print("[vigil] webcam live — move around; fake a fall to trigger an alert. 'q' to quit.")
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % WEBCAM_SAMPLE == 0:
            ev, dbg = stream.process(frame, time.monotonic())
            if ev:
                batch.append(ev)
                if maybe_alert(ev):
                    print(f"  ⚠️  ALERT: fall @ conf {ev.confidence}")
                if len(batch) >= 8:
                    write_events(batch); batch = []
            cv2.putText(frame, dbg.get("state", ""), (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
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
    ap.add_argument("--captions", help="JSON {clip_basename: caption} from "
                    "scripts/precompute_captions.py — stamps each Event")
    args = ap.parse_args()

    captions: dict[str, str] = {}
    if args.captions:
        captions = json.loads(pathlib.Path(args.captions).read_text())
        print(f"[vigil] loaded {len(captions)} precomputed captions")

    if args.webcam:
        ingest_webcam(location=args.location, person_id=args.person)
    elif args.video:
        cap_text = captions.get(os.path.basename(args.video))
        n = ingest_video(args.video, location=args.location,
                         person_id=args.person, caption=cap_text)
        print(f"[vigil] {args.video}: {n} events")
    elif args.dir:
        clips = sorted(glob.glob(os.path.join(args.dir, "**/*.*"), recursive=True))
        clips = [c for c in clips if c.lower().endswith((".mp4", ".avi", ".mkv"))]
        total = 0
        for c in tqdm(clips, desc="clips"):
            cap_text = captions.get(os.path.basename(c))
            total += ingest_video(c, location=args.location,
                                  person_id=args.person, caption=cap_text)
        print(f"[vigil] {len(clips)} clips → {total} events")
    else:
        ap.error("one of --video / --dir / --webcam required")


if __name__ == "__main__":
    main()
