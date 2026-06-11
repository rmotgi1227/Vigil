# Vigil

CLI / pipeline AI eldercare guardian. Monitors an elderly person via camera, stores
behavioral events, and lets family query activity and receive fall alerts in plain English.
Core mechanic: CV pipeline detects events (falls, activity) → ClickHouse stores the
behavioral time-series → a Claude agent answers natural-language queries against it.

## IMPORTANT — read before doing anything

- **This is a ClickHouse hackathon. ClickHouse is the visible spine of the project.**
  Lean on ClickHouse for the time-series and vector search. Postgres's role must be clearly
  justified — if it isn't pulling real weight, prefer cutting it over keeping it.
- **`.env` must be populated from `.env.example` before any script runs** (ClickHouse Cloud
  + Postgres + Anthropic keys). Scripts fail confusingly without it.
- **Build order is a hard dependency chain:** DB schemas exist first → event ingestion
  writes against them → the agent queries the resulting data. Don't assume a later stage's
  data/tables exist when working on an earlier one.

## Demo-day caveats (the build must accommodate these)

- **Qwen-VL is a latency risk under demo conditions — precompute captions offline, do not
  run it live.**
- **Fall-detection demo: use a pre-recorded, guaranteed clip for the climax moment.** Do not
  rely on a live webcam for the moment that has to work on stage.

## Stack

- Language: Python
- CV: YOLO, MediaPipe, CLIP, Qwen-VL
- Databases: Postgres (OLTP / raw events), ClickHouse (OLAP / time-series / vector search)
- Agent: Claude (Anthropic API)
- Dashboard: Hex
- Config: `.env` (ClickHouse Cloud + Postgres + Anthropic keys)

## Layout

- `vigil/` — core package (config, events, db, cv, ingest, alerts, agent)
- `sql/` — `postgres_schema.sql` + `clickhouse_schema.sql`
- `scripts/` — `setup_db.py`, `seed_baseline.py`, `get_datasets.md`
- `hex/` — dashboard queries + build notes
- `data/` — datasets

Conventions: DB schemas live in `sql/`, not in application code.

## Commands

- Ingest from dir: `python -m vigil.ingest --dir data/urfd --location living_room`
- Live webcam: `python -m vigil.ingest --webcam`
- Run agent: `python -m vigil.agent "your question here"`
- Set up DBs: `python scripts/setup_db.py`
- Seed data: `python scripts/seed_baseline.py`
- Tests: not set up yet
- Lint: not set up yet

## Working agreements

- Verify your work before calling a task done — run it / test it; don't just assume it works.
- Fix the root cause, not the symptom. Don't paper over a problem with a workaround or retry.
- If you don't know something or it's not in context, say "I don't know" rather than guessing.
- When fixing a bug, write a failing test first and confirm it fails before implementing the fix.
