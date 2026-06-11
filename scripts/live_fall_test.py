"""Live fall-detector tuning harness — NO database, just your webcam.

Run this to dial in the fall thresholds against your own body before the demo:

    python scripts/live_fall_test.py

On screen:
  - pose skeleton overlay
  - current STATE (upright / falling / on_ground) + smoothed activity
  - torso angle + plunge magnitude (the two numbers that drive detection)
  - FPS
  - a big red "FALL DETECTED" banner for ~2s each time one fires

Keys:
  q : quit      r : reset detector      [ / ] : loosen / tighten drop sensitivity

Tuning tips:
  - Too many false alarms (sitting fast triggers it): raise ground_sustain_s,
    or raise drop_delta with ']'.
  - Misses real falls: lower drop_delta with '[', or lower horizontal_angle.
"""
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
    cap = cv2.VideoCapture(0)
    cfg = FallConfig()
    det = FallDetector(cfg)
    prev_cx = None
    fall_banner_until = 0.0
    last_t = time.monotonic()
    fps = 0.0

    print("[live] q quit · r reset · [ looser · ] tighter")
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        now = time.monotonic()
        fps = 0.9 * fps + 0.1 * (1.0 / max(now - last_t, 1e-3))
        last_t = now

        landmarks = extract_pose(frame)
        feat = pose_features(landmarks, now)
        out = det.update(feat)

        moving = prev_cx is not None and abs(feat.centroid_x - prev_cx) > 0.03
        prev_cx = feat.centroid_x if feat.visible else prev_cx
        activity = "fall" if out["state"] == "on_ground" else classify_activity(feat, moving)

        if out["fall"]:
            fall_banner_until = now + 2.0
            print(f"  ⚠️  FALL  conf={out['confidence']}  drop={out['drop']}  angle={out['torso_angle']}")

        if landmarks is not None:
            DRAW.draw_landmarks(frame, landmarks, POSE.POSE_CONNECTIONS,
                                landmark_drawing_spec=STYLE.get_default_pose_landmarks_style())

        color = {"upright": (0, 200, 0), "falling": (0, 180, 255),
                 "on_ground": (0, 0, 255)}.get(out["state"], (200, 200, 200))
        hud = [
            f"STATE: {out['state']}   ACTIVITY: {activity}",
            f"torso_angle: {out['torso_angle']:>5}   drop: {out['drop']:.3f}",
            f"drop_delta: {cfg.drop_delta:.2f}   fps: {fps:4.1f}",
        ]
        for k, line in enumerate(hud):
            cv2.putText(frame, line, (12, 28 + 26 * k),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        if now < fall_banner_until:
            h, w = frame.shape[:2]
            cv2.rectangle(frame, (0, 0), (w, h), (0, 0, 255), 18)
            cv2.putText(frame, "FALL DETECTED", (w // 2 - 230, h // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0, 0, 255), 4)

        cv2.imshow("Vigil — fall tuner", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("r"):
            det.reset(); print("[live] detector reset")
        elif key == ord("["):
            cfg.drop_delta = max(0.05, cfg.drop_delta - 0.02); print(f"drop_delta={cfg.drop_delta:.2f}")
        elif key == ord("]"):
            cfg.drop_delta = min(0.40, cfg.drop_delta + 0.02); print(f"drop_delta={cfg.drop_delta:.2f}")

    cap.release(); cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
