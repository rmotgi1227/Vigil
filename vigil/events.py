"""The Event — the single unit that flows camera → Postgres → ClickHouse."""
from __future__ import annotations
from dataclasses import dataclass, field
from datetime import datetime, timezone


@dataclass
class Event:
    person_id: str
    camera_id: str
    ts: datetime
    activity: str = "unknown"          # walking|sitting|in_bed|fall|eating|...
    location: str = "unknown"          # kitchen|bathroom|living_room|bedroom
    confidence: float = 0.0
    bbox: list[float] = field(default_factory=list)   # [x,y,w,h]
    caption: str = ""                  # Qwen-VL scene caption
    is_fall: bool = False
    embedding: list[float] = field(default_factory=list)  # 512-d CLIP vector

    @staticmethod
    def now(person_id: str, camera_id: str, **kw) -> "Event":
        return Event(person_id=person_id, camera_id=camera_id,
                     ts=datetime.now(timezone.utc), **kw)
