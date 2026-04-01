"""
Extract evenly spaced frames from a video for manual review.

Usage:
    python scripts/extract_frames.py --video path/to/video.mov
    python scripts/extract_frames.py --video path/to/video.mov --count 100
    python scripts/extract_frames.py --video path/to/video.mov --count 100 --contact_sheet
"""

import argparse
import os
import sys
import cv2
import math


def extract_frames(video_path: str, output_dir: str, target_count: int) -> list[str]:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"ERROR: Could not open video: {video_path}")
        sys.exit(1)

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    duration_sec = total_frames / fps

    print(f"Video info:")
    print(f"  Duration : {duration_sec:.1f}s")
    print(f"  FPS      : {fps:.1f}")
    print(f"  Total frames: {total_frames}")

    # Pick evenly spaced frame indices
    step = max(1, total_frames // target_count)
    frame_indices = list(range(0, total_frames, step))[:target_count]
    print(f"  Extracting: {len(frame_indices)} frames (every {step} frames)")

    os.makedirs(output_dir, exist_ok=True)

    saved = []
    for i, idx in enumerate(frame_indices):
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if not ret:
            continue
        filename = f"frame_{i+1:04d}.png"
        out_path = os.path.join(output_dir, filename)
        cv2.imwrite(out_path, frame)
        saved.append(out_path)
        print(f"  [{i+1}/{len(frame_indices)}] Saved {filename}", end="\r")

    cap.release()
    print(f"\nDone. {len(saved)} frames saved to: {output_dir}")
    return saved


def make_contact_sheet(image_paths: list[str], output_path: str, cols: int = 10):
    """Creates a single image grid so you can preview all frames at once."""
    thumb_w, thumb_h = 192, 108  # 16:9 thumbnail
    rows = math.ceil(len(image_paths) / cols)

    sheet = __import__("numpy").zeros((rows * thumb_h, cols * thumb_w, 3), dtype="uint8")

    for i, path in enumerate(image_paths):
        img = cv2.imread(path)
        if img is None:
            continue
        thumb = cv2.resize(img, (thumb_w, thumb_h))
        r, c = divmod(i, cols)
        sheet[r*thumb_h:(r+1)*thumb_h, c*thumb_w:(c+1)*thumb_w] = thumb

        # Label each thumbnail with its frame number
        label = os.path.basename(path).replace("frame_", "").replace(".png", "")
        cv2.putText(sheet, label,
                    (c*thumb_w + 4, r*thumb_h + 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)

    cv2.imwrite(output_path, sheet)
    print(f"Contact sheet saved to: {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True, help="Path to .mov or .mp4 video file")
    parser.add_argument("--count", type=int, default=100, help="Number of frames to extract (default: 100)")
    parser.add_argument("--output", default=None, help="Output folder (default: frames/<video_name>/)")
    parser.add_argument("--contact_sheet", action="store_true", help="Also generate a contact sheet grid image")
    args = parser.parse_args()

    video_name = os.path.splitext(os.path.basename(args.video))[0]
    output_dir = args.output or os.path.join("frames", video_name)

    saved_paths = extract_frames(args.video, output_dir, args.count)

    if args.contact_sheet:
        sheet_path = os.path.join(output_dir, "_contact_sheet.png")
        make_contact_sheet(saved_paths, sheet_path)
        print(f"\nOpen the contact sheet to get a quick overview before reviewing individual frames.")

    print(f"\nNext steps:")
    print(f"  1. Open the folder: open {output_dir}")
    print(f"  2. Delete any blurry, duplicate, or off-target frames")
    print(f"  3. Upload the remaining frames to Roboflow for labeling")
