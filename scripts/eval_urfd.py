"""Validate the fall detector on real recorded falls → a citable accuracy number.

Run over a folder of labeled clips. A clip counts as a positive if its filename
contains 'fall' (UR Fall / Le2i convention: fall-XX vs adl-XX). For each clip we
run the temporal detector and predict "fall" if it fires at any point.

    python scripts/eval_urfd.py --dir data/urfd
    python scripts/eval_urfd.py --dir data/le2i --label-keyword fall

Prints a confusion matrix + precision / recall / F1 — the line you cite on stage:
"X% recall on the UR Fall dataset's real recorded falls."

NOTE on URFD format: URFD ships RGB as per-frame PNG sequences, not .mp4. Either
convert sequences to video first (ffmpeg), or point --dir at Le2i (which is .avi).
The detection logic is identical; this harness just needs readable video files.
"""
import argparse
import glob
import os
import pathlib
import sys

import cv2

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from vigil.cv import VisionStream                        # noqa: E402
from vigil.fall import FallConfig                        # noqa: E402


def clip_has_fall(path: str, cfg: FallConfig, sample_every: int = 2) -> bool:
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    stream = VisionStream(location="living_room", embed_every=0, fall_config=cfg)
    fired, i = False, 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % sample_every == 0:
            ts = (cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0) or (i / fps)
            ev, dbg = stream.process(frame, ts)
            if dbg.get("fall"):
                fired = True
                break
        i += 1
    cap.release()
    return fired


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True, help="folder of labeled clips")
    ap.add_argument("--label-keyword", default="fall",
                    help="filename substring marking a true fall (default: 'fall')")
    args = ap.parse_args()

    clips = sorted(glob.glob(os.path.join(args.dir, "**/*.*"), recursive=True))
    clips = [c for c in clips if c.lower().endswith((".mp4", ".avi", ".mkv"))]
    if not clips:
        sys.exit(f"no video clips found under {args.dir}")

    cfg = FallConfig()
    tp = fp = tn = fn = 0
    for c in clips:
        truth = args.label_keyword in os.path.basename(c).lower()
        pred = clip_has_fall(c, cfg)
        tp += truth and pred
        fp += (not truth) and pred
        tn += (not truth) and (not pred)
        fn += truth and (not pred)
        mark = "✓" if truth == pred else "✗"
        print(f"  {mark} {os.path.basename(c):40} truth={truth!s:5} pred={pred!s:5}")

    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    print("\n  confusion: "
          f"TP={tp}  FP={fp}  TN={tn}  FN={fn}")
    print(f"  precision={prec:.2%}  recall={rec:.2%}  F1={f1:.2%}  (n={len(clips)})")


if __name__ == "__main__":
    main()
