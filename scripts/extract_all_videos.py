"""
Batch extract frames from all videos in data/videos/, skipping verdigris1.mov
and videos shorter than MIN_DURATION_SEC.

Frames saved to frames/<video_stem>/frame_XXXX.png

Usage:
    python scripts/extract_all_videos.py
    python scripts/extract_all_videos.py --count 30 --min_duration 10
"""

import argparse, os
import cv2

parser = argparse.ArgumentParser()
parser.add_argument("--videos_dir",   default="data/videos")
parser.add_argument("--output_dir",   default="frames")
parser.add_argument("--count",        type=int, default=30,  help="Frames per video")
parser.add_argument("--min_duration", type=int, default=8,   help="Skip videos shorter than this (seconds)")
parser.add_argument("--skip",         nargs="+", default=["verdigris1.mov"], help="Videos to skip")
args = parser.parse_args()

videos = sorted(f for f in os.listdir(args.videos_dir) if f.endswith(".mov"))

total_extracted = 0

for fname in videos:
    if fname in args.skip:
        print(f"Skipping: {fname}")
        continue

    video_path = os.path.join(args.videos_dir, fname)
    cap        = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps          = cap.get(cv2.CAP_PROP_FPS)
    duration     = total_frames / fps if fps > 0 else 0

    if duration < args.min_duration:
        print(f"Skipping (too short {duration:.0f}s): {fname}")
        cap.release()
        continue

    # Clean output folder name
    stem       = os.path.splitext(fname)[0].replace(" ", "_")
    out_dir    = os.path.join(args.output_dir, stem)
    os.makedirs(out_dir, exist_ok=True)

    step       = max(1, total_frames // args.count)
    indices    = list(range(0, total_frames, step))[:args.count]

    print(f"Extracting {len(indices)} frames from {fname} ({duration:.0f}s)...")

    saved = 0
    for i, idx in enumerate(indices):
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if not ret:
            continue
        cv2.imwrite(os.path.join(out_dir, f"frame_{i+1:04d}.png"), frame)
        saved += 1

    cap.release()
    total_extracted += saved
    print(f"  Saved {saved} frames → {out_dir}")

print(f"\nDone. Total frames extracted: {total_extracted}")
print(f"Next: review frames in {args.output_dir}/ then run active labeling")
