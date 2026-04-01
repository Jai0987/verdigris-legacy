"""
Active learning: run the trained model on unlabeled images and export
predictions as a Label Studio pre-annotation JSON.

Import the output JSON into Label Studio via:
  Project → Import → select the JSON file

Label Studio will show model predictions as editable pre-labels —
you just correct the wrong regions instead of labeling from scratch.

Usage:
    python scripts/active_label.py --images_dir frames/verdigris1 --out frames/prelabels.json
"""

import argparse, os, json
import numpy as np
import torch
import cv2
import albumentations as A
from albumentations.pytorch import ToTensorV2
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.model import get_model

CHECKPOINT = "checkpoints/best.pth"
IMG_SIZE   = 512
DEVICE     = "mps" if torch.backends.mps.is_available() else "cpu"
MIN_AREA   = 500   # ignore tiny predicted regions (noise)

CLASS_NAMES = {1: "bone", 2: "soft_tissue"}

transform = A.Compose([
    A.Resize(IMG_SIZE, IMG_SIZE),
    A.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ToTensorV2(),
])


def mask_to_polygons(binary_mask):
    """Convert a binary mask to a list of polygon point-lists (% coordinates)."""
    h, w   = binary_mask.shape
    contours, _ = cv2.findContours(
        binary_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    polygons = []
    for cnt in contours:
        if cv2.contourArea(cnt) < MIN_AREA:
            continue
        # Simplify contour to reduce point count
        eps  = 0.01 * cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, eps, True).squeeze()
        if approx.ndim != 2 or len(approx) < 3:
            continue
        points = [[float(p[0]) / w * 100, float(p[1]) / h * 100] for p in approx]
        polygons.append(points)
    return polygons


def predict_mask(model, image_path):
    orig  = cv2.imread(image_path)
    h, w  = orig.shape[:2]
    rgb   = cv2.cvtColor(orig, cv2.COLOR_BGR2RGB)
    inp   = transform(image=rgb)["image"].unsqueeze(0).float().to(DEVICE)
    with torch.no_grad():
        pred = model(inp).argmax(1).squeeze().cpu().numpy().astype(np.uint8)
    return cv2.resize(pred, (w, h), interpolation=cv2.INTER_NEAREST), h, w


def build_prelabel(image_path, model):
    fname             = os.path.basename(image_path)
    pred_mask, h, w   = predict_mask(model, image_path)

    results = []
    for class_id, class_name in CLASS_NAMES.items():
        binary = (pred_mask == class_id).astype(np.uint8)
        for points in mask_to_polygons(binary):
            results.append({
                "original_width":  w,
                "original_height": h,
                "image_rotation":  0,
                "value": {
                    "points":       points,
                    "closed":       True,
                    "polygonlabels": [class_name],
                },
                "from_name": "label",
                "to_name":   "image",
                "type":      "polygonlabels",
            })

    from urllib.parse import quote
    abs_path = os.path.abspath(fname)
    encoded  = quote(abs_path, safe="/")
    return {
        "data":        {"image": f"/data/local-files/?d={encoded}"},
        "predictions": [{"result": results, "score": 0.9}],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--images_dir", required=True,
                        help="Folder of unlabeled PNG frames")
    parser.add_argument("--out", default="frames/prelabels.json",
                        help="Output Label Studio JSON path")
    args = parser.parse_args()

    model  = get_model(weights=CHECKPOINT).to(DEVICE)
    model.eval()

    # Collect PNGs recursively from all subfolders
    image_files = []
    for root, dirs, files in os.walk(args.images_dir):
        for f in sorted(files):
            if f.endswith(".png") and not f.startswith("_"):
                image_files.append(os.path.join(root, f))
    image_files = sorted(image_files)
    print(f"Running inference on {len(image_files)} images...")

    tasks = []
    for i, fname in enumerate(image_files):
        task = build_prelabel(fname, model)
        tasks.append(task)
        print(f"  [{i+1}/{len(image_files)}] {fname}", end="\r")

    with open(args.out, "w") as f:
        json.dump(tasks, f, indent=2)

    print(f"\nSaved {len(tasks)} pre-annotations → {args.out}")
    print("\nNext: Import this JSON into Label Studio")
    print("  Project → Import → select", args.out)
    print("  Review predictions, fix mistakes, export, retrain.")
