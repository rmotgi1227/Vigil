"""Fall-detector tuning harness — skeleton overlay + FALL banner.

Two sources:
  • webcam (default):   python scripts/live_fall_test.py
  • a recorded clip:    python scripts/live_fall_test.py --video ~/Desktop/fall.mov

The --video path is handy when you don't want to grant the terminal camera access:
record yourself with QuickTime ("New Movie Recording") or Photo Booth, then run the
detector on the file. That clip also doubles as your demo-day fallback recording.

On screen: pose skeleton, STATE (upright/falling/on_ground), smoothed activity,
torso angle + plunge magnitude, FPS, and a red "FALL DETECTED" banner (~2s) on each fire.

Keys:  q quit · r reset · [ looser · ] tighter · space pause (video) · l toggle loop
"""
import argparse
import pathlib
import sys
import time

import cv2

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import mediapipe as mp                                   # noqa: E402
from vigil.cv import extract_pose, pose_features, classify_activity  # noqa: E402
from vigil.fall import FallDetector, FallConfig          # noqa: E402

DRAW = mp.solutions.drawing_utils
STYLE = mp.solutions.drawing_styles
POSE = mp.solutions.pose


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", help="path to a recorded clip; omit to use the webcam")
    ap.add_argument("--loop", action="store_true", help="loop the video file")
    args = ap.parse_args()

    is_video = bool(args.video)
    cap = cv2.VideoCapture(args.video if is_video else 0)
    if not cap.isOpened():
        sys.exit(f"could not open {'video '+args.video if is_video else 'webcam'}")

    cfg = FallConfig()
    det = FallDetector(cfg)
    prev_cx = None
    fall_banner_until = 0.0
    last_t = time.monotonic()
    fps = 0.0
    paused = False
    loop = args.loop

    print(f"[tuner] source={'video:'+args.video if is_video else 'webcam'} · "
          "q quit · r reset · [ looser · ] tighter · space pause · l loop")
    while True:
        if not paused:
            ok, frame = cap.read()
            if not ok:
                if is_video and loop:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    det.reset()
                    continue
                break

            # timestamp: video uses its own clock so fall timing is correct; webcam uses wall clock
            now = (cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0) if is_video else time.monotonic()
            wall = time.monotonic()
            fps = 0.9 * fps + 0.1 * (1.0 / max(wall - last_t, 1e-3))
            last_t = wall

            landmarks = extract_pose(frame)
            feat = pose_features(landmarks, now)
            out = det.update(feat)

            moving = prev_cx is not None and abs(feat.centroid_x - prev_cx) > 0.03
            prev_cx = feat.centroid_x if feat.visible else prev_cx
            activity = "fall" if out["state"] == "on_ground" else classify_activity(feat, moving)

            if out["fall"]:
                fall_banner_until = wall + 2.0
                print(f"  ⚠️  FALL  conf={out['confidence']}  drop={out['drop']}  angle={out['torso_angle']}")

            disp = frame.copy()
            if landmarks is not None:
                DRAW.draw_landmarks(disp, landmarks, POSE.POSE_CONNECTIONS,
                                    landmark_drawing_spec=STYLE.get_default_pose_landmarks_style())

            color = {"upright": (0, 200, 0), "falling": (0, 180, 255),
                     "on_ground": (0, 0, 255)}.get(out["state"], (200, 200, 200))
            hud = [
                f"STATE: {out['state']}   ACTIVITY: {activity}",
                f"torso_angle: {out['torso_angle']:>5}   drop: {out['drop']:.3f}",
                f"drop_delta: {cfg.drop_delta:.2f}   fps: {fps:4.1f}",
            ]
            for k, line in enumerate(hud):
                cv2.putText(disp, line, (12, 28 + 26 * k),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            if wall < fall_banner_until:
                h, w = disp.shape[:2]
                cv2.rectangle(disp, (0, 0), (w, h), (0, 0, 255), 18)
                cv2.putText(disp, "FALL DETECTED", (w // 2 - 230, h // 2),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0, 0, 255), 4)
            cv2.imshow("Vigil — fall tuner", disp)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("r"):
            det.reset(); print("[tuner] detector reset")
        elif key == ord(" "):
            paused = not paused
        elif key == ord("l"):
            loop = not loop; print(f"[tuner] loop={loop}")
        elif key == ord("["):
            cfg.drop_delta = max(0.05, cfg.drop_delta - 0.02); print(f"drop_delta={cfg.drop_delta:.2f}")
        elif key == ord("]"):
            cfg.drop_delta = min(0.40, cfg.drop_delta + 0.02); print(f"drop_delta={cfg.drop_delta:.2f}")

    cap.release(); cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
