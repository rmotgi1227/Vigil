"""Computer vision pipeline: frame → Event.

Three signals per frame:
  1. YOLO        → person bbox + objects (where is she, near what)
  2. MediaPipe   → pose keypoints → activity + FALL heuristic
  3. CLIP        → 512-d embedding for semantic search

Models load lazily so importing this module is cheap (matters for tests/agent).
Each model is wrapped so a teammate can swap implementations without touching ingest.
"""
from __future__ import annotations
import numpy as np

from .config import settings
from .events import Event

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
        _pose = mp.solutions.pose.Pose(model_complexity=1)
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


# ── Signal extractors ────────────────────────────────────────────────────────
def detect_person(frame) -> tuple[list[float], float]:
    """Return (bbox [x,y,w,h], confidence) for the most confident person, else ([],0)."""
    res = _get_yolo().predict(frame, classes=[0], verbose=False)  # class 0 = person
    best, best_conf = [], 0.0
    for r in res:
        for b in r.boxes:
            c = float(b.conf)
            if c > best_conf:
                x1, y1, x2, y2 = b.xyxy[0].tolist()
                best, best_conf = [x1, y1, x2 - x1, y2 - y1], c
    return best, best_conf


def classify_activity(frame) -> tuple[str, bool, float]:
    """Pose-based activity + fall flag.

    FALL HEURISTIC (good enough for the demo, tune at the event):
      torso roughly horizontal (shoulders & hips at similar height, low in frame)
      → fall. Validate against UR Fall dataset; threshold in settings.fall_conf_threshold.
    """
    import mediapipe as mp
    h, w = frame.shape[:2]
    rgb = frame[:, :, ::-1]
    result = _get_pose().process(rgb)
    if not result.pose_landmarks:
        return "unknown", False, 0.0

    lm = result.pose_landmarks.landmark
    P = mp.solutions.pose.PoseLandmark
    sh_y = (lm[P.LEFT_SHOULDER].y + lm[P.RIGHT_SHOULDER].y) / 2
    hip_y = (lm[P.LEFT_HIP].y + lm[P.RIGHT_HIP].y) / 2

    # vertical span of the body (small span + low position => lying down)
    span = abs(hip_y - sh_y)
    horizontal = span < 0.12 and hip_y > 0.55
    if horizontal:
        return "fall", True, 0.8
    if hip_y > 0.7:
        return "sitting", False, 0.6
    return "walking", False, 0.6


def embed(frame) -> list[float]:
    """CLIP image embedding (512-d) for semantic search."""
    import torch
    from PIL import Image
    model, preprocess = _get_clip()
    img = Image.fromarray(frame[:, :, ::-1])
    with torch.no_grad():
        feats = model.encode_image(preprocess(img).unsqueeze(0))
        feats = feats / feats.norm(dim=-1, keepdim=True)
    return feats[0].tolist()


# ── The pipeline ─────────────────────────────────────────────────────────────
def frame_to_event(frame, *, person_id: str | None = None,
                   camera_id: str | None = None,
                   location: str = "unknown",
                   with_embedding: bool = True) -> Event | None:
    """Full frame → Event. Returns None if no person present."""
    bbox, conf = detect_person(frame)
    if conf == 0.0:
        return None
    activity, is_fall, act_conf = classify_activity(frame)
    e = Event.now(
        person_id=person_id or settings.person_id,
        camera_id=camera_id or settings.camera_id,
        activity=activity, location=location,
        confidence=max(conf, act_conf), bbox=bbox, is_fall=is_fall,
    )
    if with_embedding:
        e.embedding = embed(frame)
    return e
