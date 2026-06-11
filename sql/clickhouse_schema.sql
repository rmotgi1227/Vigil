-- Vigil OLAP layer (ClickHouse) — the BRAIN.
-- High-volume behavioral time-series + CLIP vectors + baseline/anomaly rollups.
-- This is where the "compare today vs 30 days of baseline in milliseconds" magic lives.

CREATE DATABASE IF NOT EXISTS vigil;

-- Raw events mirrored from Postgres (the firehose). One row per detection.
CREATE TABLE IF NOT EXISTS vigil.events
(
    person_id   LowCardinality(String),
    camera_id   LowCardinality(String),
    ts          DateTime64(3),
    activity    LowCardinality(String),
    location    LowCardinality(String),
    confidence  Float32,
    is_fall     UInt8,
    caption     String,
    embedding   Array(Float32)              -- CLIP image embedding (512-d) for semantic search
)
ENGINE = MergeTree
ORDER BY (person_id, ts);

-- Vector ANN index for "show me when she seemed confused" semantic search.
-- (ClickHouse approximate vector search — the Gen-AI/vector flex.)
ALTER TABLE vigil.events
    ADD INDEX IF NOT EXISTS idx_embedding embedding TYPE vector_similarity('hnsw', 'cosineDistance', 512);

-- ── Behavioral rollups (the time-series brain) ──────────────────────────────

-- Per-day minutes spent in each activity, per person. Feeds the routine timeline + baselines.
CREATE TABLE IF NOT EXISTS vigil.activity_daily
(
    person_id  LowCardinality(String),
    day        Date,
    activity   LowCardinality(String),
    minutes    Float64
)
ENGINE = SummingMergeTree
ORDER BY (person_id, day, activity);

CREATE MATERIALIZED VIEW IF NOT EXISTS vigil.activity_daily_mv
TO vigil.activity_daily AS
SELECT
    person_id,
    toDate(ts)                         AS day,
    activity,
    count() / 60.0                     AS minutes   -- assumes ~1 event/sec sampling
FROM vigil.events
GROUP BY person_id, day, activity;

-- Per-hour location visit counts — drives "how often in the bathroom" anomaly.
CREATE TABLE IF NOT EXISTS vigil.location_hourly
(
    person_id  LowCardinality(String),
    hour       DateTime,
    location   LowCardinality(String),
    visits     UInt64
)
ENGINE = SummingMergeTree
ORDER BY (person_id, hour, location);

CREATE MATERIALIZED VIEW IF NOT EXISTS vigil.location_hourly_mv
TO vigil.location_hourly AS
SELECT
    person_id,
    toStartOfHour(ts)  AS hour,
    location,
    count()            AS visits
FROM vigil.events
GROUP BY person_id, hour, location;

-- Alerts raised by the pipeline (falls + anomalies). Mirrors PG `alerts` so the
-- alert path doesn't hard-depend on Postgres being up — Hex + the agent read
-- from here. PG `alerts` stays as the OLTP record of truth.
CREATE TABLE IF NOT EXISTS vigil.alerts
(
    person_id  LowCardinality(String),
    ts         DateTime64(3),
    kind       LowCardinality(String),    -- 'fall' | 'anomaly'
    severity   LowCardinality(String),    -- 'alert' | 'notice'
    message    String
)
ENGINE = MergeTree
ORDER BY (person_id, ts);

-- ── Baseline + anomaly query (run this in the agent / Hex) ───────────────────
-- 30-day baseline per activity vs today. >2 std dev = flag. This is THE demo query.
--
--   WITH base AS (
--       SELECT activity, avg(minutes) AS mu, stddevPop(minutes) AS sd
--       FROM vigil.activity_daily
--       WHERE person_id = {person:String} AND day >= today() - 30 AND day < today()
--       GROUP BY activity
--   ),
--   today_act AS (
--       SELECT activity, sum(minutes) AS mins
--       FROM vigil.activity_daily
--       WHERE person_id = {person:String} AND day = today()
--       GROUP BY activity
--   )
--   SELECT t.activity, t.mins, b.mu, b.sd,
--          (t.mins - b.mu) / nullIf(b.sd, 0) AS z
--   FROM today_act t JOIN base b USING (activity)
--   WHERE abs(z) > 2
--   ORDER BY abs(z) DESC;
