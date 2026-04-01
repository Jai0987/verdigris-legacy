"""
Generate side-by-side comparison images: original (left) | prediction overlay (right).
Output saved to results/comparison/<filename>.png

Usage:
    python scripts/make_comparisons.py
"""

import os, sys
import numpy as np
import torch
import cv2
import albumentations as A
from albumentations.pytorch import ToTensorV2
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.model import get_model

CHECKPOINT = "checkpoints/best.pth"
IMAGES_DIR = "data/images"
OUT_DIR    = "results/comparison"
IMG_SIZE   = 512
ALPHA      = 0.45
DEVICE     = "mps" if torch.backends.mps.is_available() else "cpu"
COLORS     = {1: (0, 0, 255), 2: (0, 255, 0)}  # BGR: bone=red, soft_tissue=green

transform = A.Compose([
    A.Resize(IMG_SIZE, IMG_SIZE),
    A.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ToTensorV2(),
])

os.makedirs(OUT_DIR, exist_ok=True)
model = get_model(weights=CHECKPOINT).to(DEVICE)
model.eval()

image_files = sorted(f for f in os.listdir(IMAGES_DIR) if f.endswith(".png"))
print(f"Generating comparisons for {len(image_files)} images...")

for i, fname in enumerate(image_files):
    img_path = os.path.join(IMAGES_DIR, fname)
    orig = cv2.imread(img_path)
    h, w = orig.shape[:2]

    rgb = cv2.cvtColor(orig, cv2.COLOR_BGR2RGB)
    inp = transform(image=rgb)["image"].unsqueeze(0).float().to(DEVICE)
    with torch.no_grad():
        pred = model(inp).argmax(1).squeeze().cpu().numpy().astype(np.uint8)
    pred = cv2.resize(pred, (w, h), interpolation=cv2.INTER_NEAREST)

    overlay = orig.copy()
    for class_id, color in COLORS.items():
        mask = pred == class_id
        overlay[mask] = (
            overlay[mask].astype(np.float32) * (1 - ALPHA)
            + np.array(color, dtype=np.float32) * ALPHA
        ).astype(np.uint8)

    # Legend on overlay
    for y, (cid, label) in enumerate([(1, "Bone (unsafe)"), (2, "Safe path")], start=1):
        cv2.rectangle(overlay, (10, y*30 - 15), (30, y*30 + 5), COLORS[cid], -1)
        cv2.putText(overlay, label, (38, y*30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    # Side-by-side: pad both to same height (should already match), stack horizontally
    divider = np.full((h, 4, 3), 80, dtype=np.uint8)  # thin grey divider
    comparison = np.hstack([orig, divider, overlay])

    out_path = os.path.join(OUT_DIR, fname)
    cv2.imwrite(out_path, comparison)
    print(f"  [{i+1}/{len(image_files)}] {fname}", end="\r")

print(f"\nDone. {len(image_files)} comparisons saved to {OUT_DIR}/")
