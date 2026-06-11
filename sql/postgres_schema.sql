-- Vigil OLTP layer (Postgres) — raw events land here first.
-- This is the "OLTP" half of the OLTP+OLAP bonus. Events stream from here into ClickHouse.

CREATE TABLE IF NOT EXISTS events (
    id           BIGSERIAL PRIMARY KEY,
    person_id    TEXT        NOT NULL,
    camera_id    TEXT        NOT NULL,
    ts           TIMESTAMPTZ NOT NULL,
    activity     TEXT,                       -- e.g. 'walking','sitting','in_bed','fall','eating'
    location     TEXT,                       -- room/zone: 'kitchen','bathroom','living_room','bedroom'
    confidence   REAL,
    bbox         JSONB,                      -- [x,y,w,h]
    caption      TEXT,                       -- Qwen-VL scene caption
    is_fall      BOOLEAN     DEFAULT FALSE,
    created_at   TIMESTAMPTZ DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_events_person_ts ON events (person_id, ts);
CREATE INDEX IF NOT EXISTS idx_events_fall ON events (is_fall) WHERE is_fall;

-- Alerts that have been raised (so we don't double-fire / can show a feed).
CREATE TABLE IF NOT EXISTS alerts (
    id           BIGSERIAL PRIMARY KEY,
    person_id    TEXT        NOT NULL,
    ts           TIMESTAMPTZ NOT NULL,
    kind         TEXT        NOT NULL,        -- 'fall' | 'anomaly'
    severity     TEXT        NOT NULL,        -- 'notice' | 'alert' | 'emergency'
    message      TEXT        NOT NULL,
    resolved     BOOLEAN     DEFAULT FALSE,
    created_at   TIMESTAMPTZ DEFAULT now()
);
