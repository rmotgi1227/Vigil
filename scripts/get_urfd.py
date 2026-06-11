"""Download URFD fall RGB zips (cam0) and unpack into data/urfd/.

Pulls falls 1..N from http://fenix.ur.edu.pl/mkepski/ds (Kepski & Kwolek 2014,
CC BY-NC-SA 4.0). Only the cam0 RGB stream is fetched — Vigil's CV pipeline
uses RGB pose, not depth or accelerometer.

After this, ingest into ClickHouse:
    python -m vigil.ingest --dir data/urfd --location bathroom

    python scripts/get_urfd.py            # default: falls 1..5
    python scripts/get_urfd.py --count 10 # falls 1..10
"""
import argparse
import pathlib
import sys
import urllib.request
import zipfile

BASE = "https://fenix.ur.edu.pl/mkepski/ds/data"
ROOT = pathlib.Path(__file__).resolve().parents[1] / "data" / "urfd"


def fetch(url: str, dest: pathlib.Path):
    if dest.exists() and dest.stat().st_size > 1000:
        print(f"  skip (cached): {dest.name}")
        return
    print(f"  download: {url}")
    with urllib.request.urlopen(url) as r, open(dest, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        seen = 0
        while chunk := r.read(1 << 20):
            f.write(chunk)
            seen += len(chunk)
            if total:
                pct = 100 * seen / total
                print(f"\r    {seen/1e6:.1f}/{total/1e6:.1f} MB ({pct:.0f}%)",
                      end="", flush=True)
        print()


def unpack_to_video(zip_path: pathlib.Path, out_video: pathlib.Path):
    """URFD ships PNG sequences. Unzip then mux into mp4 so vigil.ingest can read it."""
    if out_video.exists():
        print(f"  skip mux (cached): {out_video.name}")
        return
    extract_dir = zip_path.with_suffix("")
    extract_dir.mkdir(exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(extract_dir)
    pngs = sorted(extract_dir.rglob("*.png"))
    if not pngs:
        print(f"  ! no PNGs in {zip_path.name}")
        return
    import cv2
    sample = cv2.imread(str(pngs[0]))
    h, w = sample.shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_video), fourcc, 30.0, (w, h))
    for p in pngs:
        img = cv2.imread(str(p))
        if img is not None:
            writer.write(img)
    writer.release()
    print(f"  muxed: {out_video.name} ({len(pngs)} frames @ 30fps)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--count", type=int, default=5, help="number of fall clips")
    ap.add_argument("--start", type=int, default=1)
    ap.add_argument("--keep-frames", action="store_true",
                    help="don't delete extracted PNGs after muxing mp4")
    args = ap.parse_args()

    ROOT.mkdir(parents=True, exist_ok=True)
    for i in range(args.start, args.start + args.count):
        name = f"fall-{i:02d}-cam0-rgb"
        url = f"{BASE}/{name}.zip"
        zip_path = ROOT / f"{name}.zip"
        mp4_path = ROOT / f"fall-{i:02d}.mp4"
        print(f"[urfd] fall-{i:02d}")
        try:
            fetch(url, zip_path)
        except Exception as e:
            print(f"  ! fetch failed: {e}")
            continue
        unpack_to_video(zip_path, mp4_path)
        if not args.keep_frames:
            extract_dir = zip_path.with_suffix("")
            if extract_dir.exists():
                import shutil
                shutil.rmtree(extract_dir)

    print(f"\n[urfd] done. Ingest with:")
    print(f"  python -m vigil.ingest --dir data/urfd --location bathroom")


if __name__ == "__main__":
    sys.exit(main())
