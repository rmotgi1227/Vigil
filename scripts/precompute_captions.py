"""Precompute Qwen-VL captions for video clips → data/<dir>/captions.json.

CLAUDE.md says Qwen-VL must not run live — too slow under demo conditions.
This script runs it offline ahead of time. Each clip is sampled at its middle
frame (or `--frames N` evenly spaced frames, captions concatenated) and run
through Qwen2-VL-2B-Instruct to produce a short caption.

The resulting JSON maps clip basename → caption. `vigil.ingest --captions` reads
it and stamps each Event with the clip's caption.

    python scripts/precompute_captions.py --dir data/urfd
    python scripts/precompute_captions.py --dir data/urfd --frames 3
"""
import argparse
import json
import pathlib
import sys
import time

import cv2

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

MODEL_ID = "Qwen/Qwen2-VL-2B-Instruct"
PROMPT = ("In one short sentence (≤15 words), describe what the person is doing "
          "and where they appear to be. Focus on posture and apparent activity.")


def sample_frames(video_path: pathlib.Path, n: int):
    cap = cv2.VideoCapture(str(video_path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    if n == 1:
        idxs = [total // 2]
    else:
        step = max(1, total // (n + 1))
        idxs = [step * (i + 1) for i in range(n)]
    frames = []
    for idx in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if ok:
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    cap.release()
    return frames


def load_model():
    import torch
    from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"[qwen-vl] loading {MODEL_ID} on {device} (first run downloads ~4GB)…")
    t0 = time.time()
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        MODEL_ID, dtype=torch.float16 if device == "mps" else torch.float32
    ).to(device)
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    print(f"[qwen-vl] loaded in {time.time()-t0:.1f}s")
    return model, processor, device


def caption_frame(model, processor, device, pil_image) -> str:
    import torch
    messages = [{"role": "user", "content": [
        {"type": "image", "image": pil_image},
        {"type": "text", "text": PROMPT},
    ]}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=[pil_image], padding=True, return_tensors="pt").to(device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=48, do_sample=False)
    trimmed = [o[len(i):] for i, o in zip(inputs.input_ids, out)]
    return processor.batch_decode(trimmed, skip_special_tokens=True)[0].strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True, help="folder of .mp4 clips")
    ap.add_argument("--frames", type=int, default=1, help="frames per clip to caption")
    ap.add_argument("--out", default=None, help="output JSON (default: <dir>/captions.json)")
    args = ap.parse_args()

    src = pathlib.Path(args.dir)
    out = pathlib.Path(args.out) if args.out else src / "captions.json"
    clips = sorted([p for p in src.glob("*.mp4")])
    if not clips:
        sys.exit(f"no .mp4 clips under {src}")

    from PIL import Image
    model, processor, device = load_model()

    captions: dict[str, str] = {}
    if out.exists():
        captions = json.loads(out.read_text())
        print(f"[qwen-vl] resuming from {len(captions)} cached captions")

    for clip in clips:
        if clip.name in captions:
            print(f"  skip (cached): {clip.name} → {captions[clip.name][:60]}")
            continue
        frames = sample_frames(clip, args.frames)
        if not frames:
            print(f"  ! no frames in {clip.name}")
            continue
        parts = []
        t0 = time.time()
        for fr in frames:
            parts.append(caption_frame(model, processor, device, Image.fromarray(fr)))
        cap_text = " ".join(parts) if args.frames > 1 else parts[0]
        captions[clip.name] = cap_text
        print(f"  {clip.name} ({time.time()-t0:.1f}s) → {cap_text}")
        out.write_text(json.dumps(captions, indent=2))

    print(f"\n[qwen-vl] {len(captions)} captions → {out}")


if __name__ == "__main__":
    main()
