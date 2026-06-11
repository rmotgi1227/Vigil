# Datasets — the "grounded in real data" backbone

Download these the morning of (they're public). Put clips under `data/<name>/`.
Then ingest:  `python -m vigil.ingest --dir data/urfd --location living_room`

| Dataset | Grounds the claim | Where |
|---|---|---|
| **UR Fall Detection (URFD)** | "real recorded falls" | http://fenix.ur.edu.pl/~mkepski/ds/uf.html |
| **Le2i Fall** | falls + daily activity, multiple rooms | search "Le2i fall detection dataset" |
| **Toyota Smarthome** | real elderly daily routines (request access) | https://project.inria.fr/toyotasmarthome/ |
| **CASAS** | months of real in-home behavior -> baselines | http://casas.wsu.edu/datasets/ |

## Priority order (time-boxed)
1. **URFD first** — small, real falls, gets the fall pipeline grounded fast.
2. **Le2i** — adds varied ADL/rooms for the routine timeline.
3. **CASAS** — if time, map its sensor logs into `activity_daily` for a *real* baseline
   (replaces `scripts/seed_baseline.py`). This upgrades the anomaly claim from
   "synthetic" to "real longitudinal data."

## Demo honesty
Say it plainly: real datasets prove the CV + the math; the live webcam proves it
runs in real time. Don't claim the seeded baseline is real — show the URFD/Le2i
events flowing in and you've earned "grounded in real data."
