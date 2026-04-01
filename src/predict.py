"""
Run inference and save overlay images.
  Red   = bone (unsafe)
  Green = soft tissue (safe needle path)

Usage:
    python -m src.predict                                    # all data/images/
    python -m src.predict --image data/images/frame_0001.png
"""

import argparse, os
import numpy as np
import torch
import cv2
import albumentations as A
from albumentations.pytorch import ToTensorV2

from src.model import get_model

CHECKPOINT = "checkpoints/best.pth"
OUTPUT_DIR = "results"
IMG_SIZE   = 512
ALPHA      = 0.45
DEVICE     = "mps" if torch.backends.mps.is_available() else "cpu"

COLORS = {1: (0, 0, 255), 2: (0, 255, 0)}  # BGR: bone=red, soft_tissue=green

transform = A.Compose([
    A.Resize(IMG_SIZE, IMG_SIZE),
    A.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ToTensorV2(),
])


def load_model():
    model = get_model(weights=CHECKPOINT).to(DEVICE)
    model.eval()
    return model


def predict_single(model, image_path: str, out_path: str):
    orig     = cv2.imread(image_path)
    h, w     = orig.shape[:2]
    rgb      = cv2.cvtColor(orig, cv2.COLOR_BGR2RGB)
    inp      = transform(image=rgb)["image"].unsqueeze(0).float().to(DEVICE)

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

    # Legend
    for y, (cid, label) in enumerate([(1, "Bone (unsafe)"), (2, "Safe path")], start=1):
        cv2.rectangle(overlay, (10, y*30 - 15), (30, y*30 + 5), COLORS[cid], -1)
        cv2.putText(overlay, label, (38, y*30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    cv2.imwrite(out_path, overlay)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", default=None)
    args = parser.parse_args()

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    model = load_model()

    paths = ([args.image] if args.image else
             sorted(os.path.join("data/images", f)
                    for f in os.listdir("data/images") if f.endswith(".png")))

    for p in paths:
        out = os.path.join(OUTPUT_DIR, os.path.basename(p))
        predict_single(model, p, out)
        print(f"Saved: {out}")
