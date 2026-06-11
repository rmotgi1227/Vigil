"""Computer vision pipeline: frames → Events, with TEMPORAL fall detection.

Per frame we extract three signals:
  1. MediaPipe pose → keypoints → pose features (centroid, torso angle, aspect)
  2. FallDetector   → temporal state machine over those features (see fall.py)
  3. CLIP           → 512-d embedding for semantic search (throttled — it's slow)

The stateful `VisionStream` is the real entry point: feed it frames, get Events.
ingest.py and the live tuning harness both drive it, so behavior is identical
between "real dataset" and "live webcam".

Models load lazily so importing this module stays cheap.
"""
from __future__ import annotations
from collections import deque

import cv2
import numpy as np

from .config import settings
from .events import Event
from .fall import FallDetector, FallConfig, PoseFeatures

# Lazy singletons -------------------------------------------------------------
_yolo = None
_pose = None
_clip = None
_clip_preprocess = None


def _get_yolo():
    global _yolo
    if _yolo is None:
        from ultralytics import YOLO
        _yolo = YOLO("yolo11n.pt")          # nano = fast, demo-friendly
    return _yolo


def _get_pose():
    global _pose
    if _pose is None:
        import mediapipe as mp
        _pose = mp.solutions.pose.Pose(model_complexity=1,
                                       min_detection_confidence=0.5,
                                       min_tracking_confidence=0.5)
    return _pose


def _get_clip():
    global _clip, _clip_preprocess
    if _clip is None:
        import open_clip, torch
        _clip, _, _clip_preprocess = open_clip.create_model_and_transforms(
            "ViT-B-32", pretrained="laion2b_s34b_b79k"
        )
        _clip.eval()
    return _clip, _clip_preprocess


# ── Pose → features ──────────────────────────────────────────────────────────
def extract_pose(frame):
    """Run MediaPipe; return its pose_landmarks (or None)."""
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    return _get_pose().process(rgb).pose_landmarks


def pose_features(landmarks, ts: float) -> PoseFeatures:
    """Turn MediaPipe landmarks into the scalar features the FallDetector needs."""
    import mediapipe as mp
    if landmarks is None:
        return PoseFeatures(ts=ts, centroid_y=0.0, centroid_x=0.0,
                            torso_angle=0.0, aspect=0.0, visible=False,
                            torso_visible=False)
    P = mp.solutions.pose.PoseLandmark
    lm = landmarks.landmark

    # full torso = both shoulders AND both hips confidently in view
    torso_visible = all(
        lm[i].visibility > 0.5
        for i in (P.LEFT_SHOULDER, P.RIGHT_SHOULDER, P.LEFT_HIP, P.RIGHT_HIP)
    )

    sh_x = (lm[P.LEFT_SHOULDER].x + lm[P.RIGHT_SHOULDER].x) / 2
    sh_y = (lm[P.LEFT_SHOULDER].y + lm[P.RIGHT_SHOULDER].y) / 2
    hip_x = (lm[P.LEFT_HIP].x + lm[P.RIGHT_HIP].x) / 2
    hip_y = (lm[P.LEFT_HIP].y + lm[P.RIGHT_HIP].y) / 2

    # torso angle from vertical: upright ⇒ dy dominates ⇒ ~0°, lying ⇒ dx dominates ⇒ ~90°
    dx, dy = hip_x - sh_x, hip_y - sh_y
    torso_angle = float(np.degrees(np.arctan2(abs(dx), abs(dy) + 1e-6)))

    # body bbox from sufficiently-visible landmarks → aspect ratio
    xs = [p.x for p in lm if p.visibility > 0.5]
    ys = [p.y for p in lm if p.visibility > 0.5]
    if xs and ys:
        w, h = (max(xs) - min(xs)), (max(ys) - min(ys))
        aspect = float(w / (h + 1e-6))
    else:
        aspect = 0.0

    return PoseFeatures(
        ts=ts,
        centroid_y=float((sh_y + hip_y) / 2),
        centroid_x=float((sh_x + hip_x) / 2),
        torso_angle=torso_angle,
        aspect=aspect,
        visible=True,
        torso_visible=torso_visible,
    )


def classify_activity(features: PoseFeatures, moving: bool) -> str:
    """Instantaneous activity from pose. Smoothed by VisionStream over a window."""
    if not features.visible:
        return "unknown"
    if features.torso_angle >= 50 or features.aspect >= 1.2:
        return "lying"
    if features.centroid_y >= 0.6:           # low hips, upright torso ⇒ seated
        return "sitting"
    return "walking" if moving else "standing"


# ── Embedding (CLIP) ─────────────────────────────────────────────────────────
def embed(frame) -> list[float]:
    """CLIP image embedding (512-d) for semantic search."""
    import torch
    from PIL import Image
    model, preprocess = _get_clip()
    img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    with torch.no_grad():
        feats = model.encode_image(preprocess(img).unsqueeze(0))
        feats = feats / feats.norm(dim=-1, keepdim=True)
    return feats[0].tolist()


# ── The stateful stream (the real entry point) ───────────────────────────────
class VisionStream:
    """Per-camera processor: frames in → (Event, debug) out, with temporal fall
    detection and smoothed activity. One instance per video / webcam."""

    def __init__(self, *, person_id: str | None = None, camera_id: str | None = None,
                 location: str = "living_room", embed_every: int = 15,
                 fall_config: FallConfig | None = None, move_thresh: float = 0.03):
        self.person_id = person_id or settings.person_id
        self.camera_id = camera_id or settings.camera_id
        self.location = location
        self.embed_every = embed_every
        self.move_thresh = move_thresh
        self.fall = FallDetector(fall_config)
        self._act_hist: deque[str] = deque(maxlen=7)
        self._prev_cx: float | None = None
        self._i = 0

    def _smoothed_activity(self, inst: str) -> str:
        self._act_hist.append(inst)
        return max(set(self._act_hist), key=self._act_hist.count)  # majority vote

    def process(self, frame, ts: float) -> tuple[Event | None, dict]:
        """Feed one frame. Returns (Event | None, debug-dict). Event is None when
        no person is visible. `debug` carries fall state for the live overlay."""
        self._i += 1
        landmarks = extract_pose(frame)
        feat = pose_features(landmarks, ts)
        fall_out = self.fall.update(feat)

        if not feat.visible:
            # Off-frame fall: pose is gone but the detector confirmed a fall
            # (you dropped out of view). Still emit an Event so the alert fires.
            if fall_out["fall"]:
                ev = Event.now(
                    person_id=self.person_id, camera_id=self.camera_id,
                    activity="fall", location=self.location,
                    confidence=max(fall_out["confidence"], 0.6), is_fall=True,
                )
                return ev, {**fall_out, "activity": "fall", "landmarks": None}
            return None, {**fall_out, "activity": "unknown", "landmarks": None}

        moving = (self._prev_cx is not None
                  and abs(feat.centroid_x - self._prev_cx) > self.move_thresh)
        self._prev_cx = feat.centroid_x

        inst = "fall" if fall_out["state"] == "on_ground" else classify_activity(feat, moving)
        activity = "fall" if fall_out["fall"] else self._smoothed_activity(inst)

        ev = Event.now(
            person_id=self.person_id, camera_id=self.camera_id,
            activity=activity, location=self.location,
            confidence=max(fall_out["confidence"], 0.6),
            is_fall=bool(fall_out["fall"]),
        )
        if self.embed_every and self._i % self.embed_every == 0:
            ev.embedding = embed(frame)

        return ev, {**fall_out, "activity": activity, "landmarks": landmarks}


# ── Back-compat single-frame helper (no temporal state) ──────────────────────
def detect_person(frame) -> tuple[list[float], float]:
    """YOLO person bbox + confidence (most confident person), else ([], 0)."""
    res = _get_yolo().predict(frame, classes=[0], verbose=False)
    best, best_conf = [], 0.0
    for r in res:
        for b in r.boxes:
            c = float(b.conf)
            if c > best_conf:
                x1, y1, x2, y2 = b.xyxy[0].tolist()
                best, best_conf = [x1, y1, x2 - x1, y2 - y1], c
    return best, best_conf
