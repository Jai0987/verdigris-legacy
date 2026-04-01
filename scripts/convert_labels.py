"""
Convert Label Studio JSON export to segmentation mask PNGs.

Each mask is a grayscale PNG where pixel values encode the class:
  0 = background
  1 = bone
  2 = soft_tissue

Output structure:
  data/
    images/   <- copied frames
    masks/    <- generated mask PNGs (same filename as image)

Usage:
    python scripts/convert_labels.py \
        --json frames/json_verdigris1.json \
        --frames_dir frames/verdigris1 \
        --output_dir data
"""

import argparse
import json
import os
import shutil
import numpy as np
import cv2

CLASS_MAP = {
    "background": 0,
    "bone": 1,
    "soft_tissue": 2,
}


def polygon_to_mask(points_pct, img_w, img_h):
    """Convert percentage-coordinate polygon points to a binary mask."""
    pts = np.array(
        [[p[0] / 100.0 * img_w, p[1] / 100.0 * img_h] for p in points_pct],
        dtype=np.int32,
    )
    mask = np.zeros((img_h, img_w), dtype=np.uint8)
    cv2.fillPoly(mask, [pts], 1)
    return mask


def convert(json_path, frames_dir, output_dir):
    images_dir = os.path.join(output_dir, "images")
    masks_dir = os.path.join(output_dir, "masks")
    os.makedirs(images_dir, exist_ok=True)
    os.makedirs(masks_dir, exist_ok=True)

    with open(json_path) as f:
        data = json.load(f)

    print(f"Processing {len(data)} annotated images...")

    for item in data:
        # --- find source image filename ---
        file_upload = item.get("file_upload", "")
        image_url   = item.get("data", {}).get("image", "")

        if file_upload.endswith(".json") or not file_upload.endswith(".png"):
            # Imported via JSON batch: extract path from the image URL
            # e.g. http://localhost:8082/VideoStem/frame_0001.png
            if image_url.startswith("http"):
                rel = image_url.split("://", 1)[-1].split("/", 1)[-1]  # strip host
            else:
                rel = image_url.lstrip("/")
            # rel is now like "VideoStem/frame_0001.png"
            src_path = os.path.join(frames_dir, rel)
            # Use VideoStem__frame_XXXX.png to avoid collisions across videos
            parts = rel.replace("\\", "/").split("/")
            base_name = "__".join(parts) if len(parts) > 1 else parts[0]
        else:
            # Uploaded directly: "abc123-frame_0001.png"
            base_name = file_upload.split("-", 1)[-1] if "-" in file_upload else file_upload
            src_path = os.path.join(frames_dir, base_name)
            # If not found directly, search recursively
            if not os.path.exists(src_path):
                for root, _, files in os.walk(frames_dir):
                    if base_name in files:
                        src_path = os.path.join(root, base_name)
                        break

        if not os.path.exists(src_path):
            print(f"  WARNING: image not found: {src_path}, skipping")
            continue

        img = cv2.imread(src_path)
        img_h, img_w = img.shape[:2]

        # --- build mask ---
        # Start with all-zero (background)
        mask = np.zeros((img_h, img_w), dtype=np.uint8)

        annotations = item.get("annotations", [])
        if not annotations:
            print(f"  WARNING: no annotations for {base_name}, skipping")
            continue

        results = annotations[0].get("result", [])
        for r in results:
            if r.get("type") != "polygonlabels":
                continue
            val = r["value"]
            labels = val.get("polygonlabels", [])
            if not labels:
                continue
            class_name = labels[0]
            class_id = CLASS_MAP.get(class_name, 0)
            if class_id == 0:
                continue  # skip background polygons, already 0

            points = val["points"]
            # Use actual image dims from annotation metadata
            orig_w = r.get("original_width", img_w)
            orig_h = r.get("original_height", img_h)
            poly_mask = polygon_to_mask(points, orig_w, orig_h)

            # Resize poly_mask to actual image size if needed
            if (orig_w, orig_h) != (img_w, img_h):
                poly_mask = cv2.resize(poly_mask, (img_w, img_h), interpolation=cv2.INTER_NEAREST)

            mask[poly_mask == 1] = class_id

        # --- save ---
        stem = os.path.splitext(base_name)[0]
        dst_img = os.path.join(images_dir, base_name)
        dst_mask = os.path.join(masks_dir, stem + ".png")

        shutil.copy2(src_path, dst_img)
        cv2.imwrite(dst_mask, mask)
        print(f"  {base_name} -> mask saved (classes: {np.unique(mask).tolist()})")

    n_images = len(os.listdir(images_dir))
    n_masks = len(os.listdir(masks_dir))
    print(f"\nDone. {n_images} images, {n_masks} masks saved to {output_dir}/")
    print("Class encoding: 0=background, 1=bone, 2=soft_tissue")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", required=True, help="Path to Label Studio JSON export")
    parser.add_argument("--frames_dir", required=True, help="Folder containing the frame PNGs")
    parser.add_argument("--output_dir", required=True, help="Output folder (will create images/ and masks/ inside)")
    args = parser.parse_args()
    convert(args.json, args.frames_dir, args.output_dir)
