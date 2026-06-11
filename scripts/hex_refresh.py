"""Demo-time Hex refresh loop. Triggers a full project run every N seconds.

Usage:
    python scripts/hex_refresh.py            # 10s loop
    python scripts/hex_refresh.py --interval 5
    python scripts/hex_refresh.py --once     # single trigger

Reads HEX_API_TOKEN + HEX_PROJECT_ID from .env.
"""
import argparse
import os
import pathlib
import sys
import time

import requests
from dotenv import load_dotenv

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
load_dotenv()

TOKEN = os.environ["HEX_API_TOKEN"]
PROJECT = os.environ["HEX_PROJECT_ID"]
URL = f"https://app.hex.tech/api/v1/project/{PROJECT}/run"
HEADERS = {"Authorization": f"Bearer {TOKEN}", "Content-Type": "application/json"}


def trigger() -> None:
    body = {"updatePublishedResults": True}
    r = requests.post(URL, headers=HEADERS, json=body, timeout=15)
    ts = time.strftime("%H:%M:%S")
    if r.ok:
        run_id = r.json().get("runId", "?")
        print(f"[{ts}] run triggered (published refresh)  id={run_id}")
    else:
        print(f"[{ts}] FAIL  {r.status_code}  {r.text[:200]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--interval", type=int, default=10)
    ap.add_argument("--once", action="store_true")
    args = ap.parse_args()

    if args.once:
        trigger()
        return

    print(f"[hex_refresh] project={PROJECT}  every {args.interval}s  Ctrl-C to stop")
    while True:
        try:
            trigger()
        except Exception as e:
            print(f"[err] {e}")
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
