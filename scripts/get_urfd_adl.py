"""Download URFD ADL (activities of daily living) cam0 RGB zips for negative samples.

ADL clips are non-falls (sitting, lying down, picking objects). Run the fall
detector on these to measure the false-positive rate — "the detector doesn't
flag grandma taking a nap."

    python scripts/get_urfd_adl.py            # default: ADLs 1..5
    python scripts/get_urfd_adl.py --count 10
"""
import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from get_urfd import fetch, unpack_to_video, BASE, ROOT  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--count", type=int, default=5)
    ap.add_argument("--start", type=int, default=1)
    args = ap.parse_args()

    ROOT.mkdir(parents=True, exist_ok=True)
    for i in range(args.start, args.start + args.count):
        name = f"adl-{i:02d}-cam0-rgb"
        url = f"{BASE}/{name}.zip"
        zip_path = ROOT / f"{name}.zip"
        mp4_path = ROOT / f"adl-{i:02d}.mp4"
        print(f"[urfd-adl] adl-{i:02d}")
        try:
            fetch(url, zip_path)
        except Exception as e:
            print(f"  ! fetch failed: {e}")
            continue
        unpack_to_video(zip_path, mp4_path)
        extract_dir = zip_path.with_suffix("")
        if extract_dir.exists():
            import shutil
            shutil.rmtree(extract_dir)

    print(f"\n[urfd-adl] done.")


if __name__ == "__main__":
    sys.exit(main())
