"""Temporal fall detection — a pose-based state machine.

A fall is a MOTION, not a pose: a rapid downward plunge of the body's centroid,
ending in a HORIZONTAL posture that stays on the ground. Single-frame "lying
down" detection confuses sitting / bending / lounging with falls and misses the
transition entirely. This tracks the trajectory over a sliding time window and
debounces so each fall fires exactly once.

It also handles the OFF-FRAME case: with a low/desk camera you often drop out of
view as you hit the floor, so `ON_GROUND` is never seen. If you were mid-fall (a
plunge was detected) the instant before your pose vanished — and you stay gone —
that counts as a fall too. Merely WALKING out of frame stays `UPRIGHT` with no
plunge, so it does not trigger.

Pure Python, CPU, no training. Feed it `PoseFeatures` per frame; it returns the
current state and whether a fall fired this frame.

State machine:
    UPRIGHT ──(rapid drop)──► FALLING ──(lands horizontal & low)──► ON_GROUND
       ▲                          │                                    │
       │                          └─(pose vanishes & stays gone)──► FALL (off-frame)
       └──────── stands ──────────┴───────── sustained ≥ ground_sustain┘
                                                      │
                                                  FALL fires (once, then cooldown)
"""
from __future__ import annotations
from collections import deque
from dataclasses import dataclass
from enum import Enum


class State(str, Enum):
    UPRIGHT = "upright"
    FALLING = "falling"
    ON_GROUND = "on_ground"


@dataclass
class PoseFeatures:
    ts: float            # seconds (time.monotonic())
    centroid_y: float    # 0..1, 0 = top of frame; LARGER = lower in frame
    centroid_x: float    # 0..1, for walking vs standing
    torso_angle: float   # degrees from vertical: 0 = upright, 90 = horizontal
    aspect: float        # person bbox width/height; > ~1.2 ≈ lying down
    visible: bool        # was a pose detected this frame?
    torso_visible: bool = True   # are BOTH shoulders AND hips in view? (False when
                                 # sitting at a desk with hips cut off → don't trust aspect)
    knee_y: float = 0.0          # avg knee y; LARGER = lower in frame
    ankle_y: float = 0.0         # avg ankle y; LARGER = lower in frame
    legs_visible: bool = False   # both knees AND both ankles in view


@dataclass
class FallConfig:
    drop_delta: float = 0.18         # normalized centroid plunge that counts as a fall
    drop_window_s: float = 0.9       # ...measured within this many seconds
    horizontal_angle: float = 50.0   # torso angle (deg) considered horizontal
    horizontal_aspect: float = 1.3   # OR body box this wide ⇒ horizontal (only if torso visible)
    ground_centroid: float = 0.55    # centroid below this (= lower in frame) ⇒ on ground
    ground_sustain_s: float = 1.2    # must stay down this long to CONFIRM (rules out sitting)
    cooldown_s: float = 8.0          # don't re-fire within this window
    stand_angle: float = 35.0        # torso this vertical ⇒ back upright
    history_s: float = 2.0           # sliding-window length
    # off-frame ("fell out of view") detection
    offframe_drop: float = 0.15      # a plunge this big just before vanishing ⇒ suspect a fall
    lost_fall_s: float = 1.0         # ...and the pose must stay gone this long to CONFIRM


class FallDetector:
    """Stateful, single-subject fall detector. One instance per camera/stream."""

    def __init__(self, config: FallConfig | None = None):
        self.cfg = config or FallConfig()
        self.window: deque[PoseFeatures] = deque()
        self.state = State.UPRIGHT
        self._ground_since: float | None = None
        self._last_fall_ts: float = -1e9
        self._lost_since: float | None = None   # when the pose first disappeared
        self._last_drop: float = 0.0            # plunge magnitude at last visible frame

    def reset(self):
        self.window.clear()
        self.state = State.UPRIGHT
        self._ground_since = None
        self._lost_since = None
        self._last_drop = 0.0

    def _trim(self, now: float):
        while self.window and now - self.window[0].ts > self.cfg.history_s:
            self.window.popleft()

    def _max_drop(self, now: float) -> float:
        """How far the centroid has plunged below its recent high point (within drop_window_s)."""
        recent = [f for f in self.window
                  if now - f.ts <= self.cfg.drop_window_s and f.visible]
        if len(recent) < 2:
            return 0.0
        high_point = min(f.centroid_y for f in recent)   # smallest y = highest in frame
        return recent[-1].centroid_y - high_point         # positive = moved downward

    def update(self, f: PoseFeatures) -> dict:
        """Feed one frame's features. Returns a dict; `fall` is True only on the
        single frame a fall is confirmed."""
        self.window.append(f)
        self._trim(f.ts)

        # ── No pose this frame: check the OFF-FRAME (fell out of view) case ──
        if not f.visible:
            suspect = (self.state in (State.FALLING, State.ON_GROUND)
                       or self._last_drop >= self.cfg.offframe_drop)
            if suspect:
                if self._lost_since is None:
                    self._lost_since = f.ts
                lost_for = f.ts - self._lost_since
                if (lost_for >= self.cfg.lost_fall_s
                        and f.ts - self._last_fall_ts >= self.cfg.cooldown_s):
                    self._last_fall_ts = f.ts
                    self.state = State.ON_GROUND
                    conf = max(0.6, min(1.0, 0.55 + self._last_drop))
                    return {"state": self.state.value, "fall": True,
                            "confidence": round(conf, 2), "drop": round(self._last_drop, 3),
                            "torso_angle": 0.0, "offframe": True}
            else:
                self._lost_since = None
            return {"state": self.state.value, "fall": False, "confidence": 0.0,
                    "drop": 0.0, "torso_angle": 0.0, "offframe": False}

        # ── Pose visible: original plunge → horizontal → on-ground logic ──
        self._lost_since = None
        # Horizontal by torso ANGLE always; by aspect only when the full torso is in
        # view (a desk-cropped upper body has a wide aspect but is NOT lying down).
        horizontal = (f.torso_angle >= self.cfg.horizontal_angle
                      or (f.torso_visible and f.aspect >= self.cfg.horizontal_aspect))
        # Only trust "on ground" when we can actually see the torso (shoulders + hips).
        on_ground = (horizontal and f.centroid_y >= self.cfg.ground_centroid
                     and f.torso_visible)
        upright = (f.torso_angle <= self.cfg.stand_angle
                   and f.centroid_y < self.cfg.ground_centroid)
        drop = self._max_drop(f.ts)
        self._last_drop = drop            # remembered in case the pose vanishes next frame
        fired, conf = False, 0.0

        if self.state == State.UPRIGHT:
            if drop >= self.cfg.drop_delta:
                self.state = State.FALLING

        elif self.state == State.FALLING:
            if on_ground:
                self.state = State.ON_GROUND
                self._ground_since = f.ts
            elif upright:
                self.state = State.UPRIGHT          # stumble, recovered — no alert

        elif self.state == State.ON_GROUND:
            if upright:
                self.state = State.UPRIGHT          # got back up
                self._ground_since = None
            elif self._ground_since is not None:
                down_for = f.ts - self._ground_since
                if (down_for >= self.cfg.ground_sustain_s
                        and f.ts - self._last_fall_ts >= self.cfg.cooldown_s):
                    fired = True
                    self._last_fall_ts = f.ts
                    # confidence: bigger plunge + more horizontal ⇒ more certain
                    conf = max(0.6, min(1.0, 0.5 + drop + (f.torso_angle - 50) / 200))

        return {"state": self.state.value, "fall": fired, "confidence": round(conf, 2),
                "drop": round(drop, 3), "torso_angle": round(f.torso_angle, 1),
                "offframe": False}


# ── Kneel / distress detector ────────────────────────────────────────────────
# A separate signal from falls. Kneeling on the floor for an extended period
# (gardening, scrubbing, looking under a couch) is normal — but sustained
# kneeling with no recovery, especially in odd places (bathroom, bedroom),
# is a recognized eldercare distress signal: lost balance, can't get back up,
# medication episode. We flag it as a SOFT alert ("notice") rather than the
# hard fall alert.

class KneelState(str, Enum):
    NOT_KNEELING = "not_kneeling"
    KNEELING = "kneeling"
    DISTRESS = "distress"


@dataclass
class KneelConfig:
    # Pose signature: knees pulled up toward hips (small knee→ankle gap means
    # the lower leg is folded back), torso roughly upright.
    knee_ankle_gap: float = 0.10     # |knee_y - ankle_y| LESS than this ⇒ kneeling
    upright_angle: float = 35.0      # torso must be this vertical (rules out lying)
    enter_sustain_s: float = 0.8     # must hold pose this long before "kneeling"
                                     # (slow descent / tying shoes shouldn't snap-fire)
    distress_seconds: float = 10.0   # kneeling this long ⇒ DISTRESS alert
    exit_sustain_s: float = 1.0      # must be back upright this long before clearing
    cooldown_s: float = 30.0         # don't re-fire within this window


class KneelDetector:
    """Stateful kneel→distress detector. One instance per stream."""

    def __init__(self, config: KneelConfig | None = None):
        self.cfg = config or KneelConfig()
        self.state = KneelState.NOT_KNEELING
        self._kneel_since: float | None = None     # when current kneel pose began
        self._upright_since: float | None = None   # when standing back up began
        self._last_distress_ts: float = -1e9

    def reset(self):
        self.state = KneelState.NOT_KNEELING
        self._kneel_since = None
        self._upright_since = None

    def update(self, f: PoseFeatures) -> dict:
        if not f.visible or not f.legs_visible:
            # Don't change state on missing data — kneel/distress is sustained,
            # a few lost frames shouldn't reset the timer.
            return {"kneel_state": self.state.value, "distress": False,
                    "kneel_for": 0.0}

        kneel_pose = (abs(f.knee_y - f.ankle_y) <= self.cfg.knee_ankle_gap
                      and f.torso_angle <= self.cfg.upright_angle)
        fired = False
        kneel_for = 0.0

        if self.state == KneelState.NOT_KNEELING:
            if kneel_pose:
                if self._kneel_since is None:
                    self._kneel_since = f.ts
                elif f.ts - self._kneel_since >= self.cfg.enter_sustain_s:
                    self.state = KneelState.KNEELING
            else:
                self._kneel_since = None

        elif self.state == KneelState.KNEELING:
            if not kneel_pose:
                if self._upright_since is None:
                    self._upright_since = f.ts
                elif f.ts - self._upright_since >= self.cfg.exit_sustain_s:
                    self.state = KneelState.NOT_KNEELING
                    self._kneel_since = None
                    self._upright_since = None
            else:
                self._upright_since = None
                kneel_for = f.ts - (self._kneel_since if self._kneel_since is not None else f.ts)
                if (kneel_for >= self.cfg.distress_seconds
                        and f.ts - self._last_distress_ts >= self.cfg.cooldown_s):
                    fired = True
                    self._last_distress_ts = f.ts
                    self.state = KneelState.DISTRESS

        elif self.state == KneelState.DISTRESS:
            if not kneel_pose:
                if self._upright_since is None:
                    self._upright_since = f.ts
                elif f.ts - self._upright_since >= self.cfg.exit_sustain_s:
                    self.state = KneelState.NOT_KNEELING
                    self._kneel_since = None
                    self._upright_since = None
            else:
                self._upright_since = None
                kneel_for = f.ts - (self._kneel_since if self._kneel_since is not None else f.ts)

        return {"kneel_state": self.state.value, "distress": fired,
                "kneel_for": round(kneel_for, 2)}
