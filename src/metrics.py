"""
Generate metric charts for presentation.

Produces (all saved to slides/metrics/):
  1. per_class_dice.png      — bar chart: Dice per class
  2. per_class_iou.png       — bar chart: IoU per class
  3. confusion_matrix.png    — pixel-level confusion matrix (normalized)
  4. probability_maps.png    — 3 sample images with per-class probability heatmaps
  5. metrics_summary.png     — single summary card with all key numbers

Usage:
    python -m src.metrics
"""

import os, sys
import matplotlib
matplotlib.use("Agg")  # non-interactive backend — just saves, never opens a window
import numpy as np
import torch
import cv2
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap
import albumentations as A
from albumentations.pytorch import ToTensorV2

from src.model import get_model
from src.dataset import build_dataloaders

# ── Config ────────────────────────────────────────────────────────────────────
CHECKPOINT  = "checkpoints/best.pth"
IMAGES_DIR  = "data/images"
MASKS_DIR   = "data/masks"
OUT_DIR     = "slides/metrics"
IMG_SIZE    = 512
DEVICE      = "mps" if torch.backends.mps.is_available() else "cpu"
CLASS_NAMES = ["Background", "Bone", "Soft Tissue"]
CLASS_COLORS = ["#b0bec5", "#00897B", "#43A047"]
BG          = "white"
TEXT        = "#1a1a1a"
EPS         = 1e-6

os.makedirs(OUT_DIR, exist_ok=True)

# ── Load model ────────────────────────────────────────────────────────────────
print("Loading model...")
model = get_model(weights=CHECKPOINT).to(DEVICE)
model.eval()

transform = A.Compose([
    A.Resize(IMG_SIZE, IMG_SIZE),
    A.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ToTensorV2(),
])

# ── Run inference on all labeled images ───────────────────────────────────────
print("Running inference on all labeled images...")
stems = sorted(os.path.splitext(f)[0] for f in os.listdir(IMAGES_DIR) if f.endswith(".png"))

all_preds, all_targets = [], []
sample_data = []  # store a few samples for probability maps

for i, stem in enumerate(stems):
    img_path  = os.path.join(IMAGES_DIR, stem + ".png")
    mask_path = os.path.join(MASKS_DIR,  stem + ".png")
    if not os.path.exists(mask_path):
        continue

    orig = cv2.cvtColor(cv2.imread(img_path), cv2.COLOR_BGR2RGB)
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

    inp = transform(image=orig)["image"].unsqueeze(0).float().to(DEVICE)
    with torch.no_grad():
        logits = model(inp)
        probs  = torch.softmax(logits, dim=1).squeeze().cpu().numpy()  # (3, H, W)
        pred   = logits.argmax(1).squeeze().cpu().numpy().astype(np.uint8)

    # Resize back to original mask size
    h, w = mask.shape
    pred_full = cv2.resize(pred, (w, h), interpolation=cv2.INTER_NEAREST)

    all_preds.append(pred_full.flatten())
    all_targets.append(mask.flatten())

    # Save 4 evenly spaced samples for probability map visualization
    if i % max(1, len(stems) // 4) == 0 and len(sample_data) < 4:
        sample_data.append({
            "name": stem,
            "orig": orig,
            "mask": mask,
            "probs": probs,
            "pred": pred,
        })

    print(f"  [{i+1}/{len(stems)}] {stem}", end="\r")

print(f"\nProcessed {len(stems)} images.")

all_preds   = np.concatenate(all_preds)
all_targets = np.concatenate(all_targets)

# ── Compute metrics ───────────────────────────────────────────────────────────
def compute_dice(preds, targets, c):
    p = (preds == c)
    t = (targets == c)
    return (2 * (p & t).sum() + EPS) / (p.sum() + t.sum() + EPS)

def compute_iou(preds, targets, c):
    p = (preds == c)
    t = (targets == c)
    return ((p & t).sum() + EPS) / ((p | t).sum() + EPS)

dice_scores = [compute_dice(all_preds, all_targets, c) for c in range(3)]
iou_scores  = [compute_iou(all_preds,  all_targets, c) for c in range(3)]
pixel_acc   = (all_preds == all_targets).mean()

print(f"\n{'Class':<14} {'Dice':>8} {'IoU':>8}")
print("-" * 32)
for i, name in enumerate(CLASS_NAMES):
    print(f"{name:<14} {dice_scores[i]:>8.4f} {iou_scores[i]:>8.4f}")
print(f"\nPixel Accuracy: {pixel_acc:.4f}")
print(f"Mean Dice:      {np.mean(dice_scores):.4f}")
print(f"Mean IoU:       {np.mean(iou_scores):.4f}")

# ── 1. Per-class Dice bar chart ───────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(7, 4.5))
fig.patch.set_facecolor(BG)
ax.set_facecolor(BG)

bars = ax.bar(CLASS_NAMES, dice_scores, color=CLASS_COLORS, width=0.5, zorder=3)
ax.set_ylim(0, 1.05)
ax.set_ylabel("Dice Score", color=TEXT, fontsize=12)
ax.set_title("Per-Class Dice Score", color=TEXT, fontsize=14, fontweight="bold", pad=12)
ax.tick_params(colors=TEXT)
ax.spines[:].set_color("#cccccc")
ax.yaxis.grid(True, color="#e0e0e0", zorder=0)
ax.set_axisbelow(True)

for bar, score in zip(bars, dice_scores):
    ax.text(bar.get_x() + bar.get_width()/2, score + 0.02,
            f"{score:.3f}", ha="center", color=TEXT, fontsize=11, fontweight="bold")

plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "per_class_dice.png"), dpi=150, bbox_inches="tight", facecolor=BG)
plt.close()
print("Saved: per_class_dice.png")

# ── 2. Per-class IoU bar chart ────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(7, 4.5))
fig.patch.set_facecolor(BG)
ax.set_facecolor(BG)

bars = ax.bar(CLASS_NAMES, iou_scores, color=CLASS_COLORS, width=0.5, zorder=3)
ax.set_ylim(0, 1.05)
ax.set_ylabel("IoU Score", color=TEXT, fontsize=12)
ax.set_title("Per-Class IoU (Intersection over Union)", color=TEXT, fontsize=14, fontweight="bold", pad=12)
ax.tick_params(colors=TEXT)
ax.spines[:].set_color("#cccccc")
ax.yaxis.grid(True, color="#e0e0e0", zorder=0)
ax.set_axisbelow(True)

for bar, score in zip(bars, iou_scores):
    ax.text(bar.get_x() + bar.get_width()/2, score + 0.02,
            f"{score:.3f}", ha="center", color=TEXT, fontsize=11, fontweight="bold")

plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "per_class_iou.png"), dpi=150, bbox_inches="tight", facecolor=BG)
plt.close()
print("Saved: per_class_iou.png")

# ── 3. Confusion matrix ───────────────────────────────────────────────────────
valid = all_targets < 3
conf  = np.bincount(3 * all_targets[valid] + all_preds[valid], minlength=9).reshape(3, 3)

conf_norm = conf.astype(float) / (conf.sum(axis=1, keepdims=True) + EPS)

fig, ax = plt.subplots(figsize=(6, 5))
fig.patch.set_facecolor(BG)
ax.set_facecolor(BG)

cmap = LinearSegmentedColormap.from_list("custom", ["#ffffff", "#00897B"])
im = ax.imshow(conf_norm, cmap=cmap, vmin=0, vmax=1)
plt.colorbar(im, ax=ax).ax.yaxis.set_tick_params(color=TEXT)

ax.set_xticks(range(3)); ax.set_yticks(range(3))
ax.set_xticklabels(CLASS_NAMES, color=TEXT, fontsize=10)
ax.set_yticklabels(CLASS_NAMES, color=TEXT, fontsize=10)
ax.set_xlabel("Predicted", color=TEXT, fontsize=11)
ax.set_ylabel("Actual",    color=TEXT, fontsize=11)
ax.set_title("Pixel-Level Confusion Matrix (Normalized)", color=TEXT, fontsize=13, fontweight="bold", pad=12)

for i in range(3):
    for j in range(3):
        ax.text(j, i, f"{conf_norm[i,j]:.2f}",
                ha="center", va="center",
                color="#1a1a1a" if conf_norm[i,j] < 0.6 else "white",
                fontsize=12, fontweight="bold")

plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "confusion_matrix.png"), dpi=150, bbox_inches="tight", facecolor=BG)
plt.close()
print("Saved: confusion_matrix.png")

# ── 4. Probability maps (4 samples × 3 class heatmaps) ───────────────────────
n_samples = len(sample_data)
fig, axes = plt.subplots(n_samples, 4, figsize=(16, n_samples * 3.5))
fig.patch.set_facecolor(BG)

col_titles = ["Original", "P(Background)", "P(Bone)", "P(Soft Tissue)"]
cmaps      = ["gray", "gray", "YlGn", "YlGn"]

for row, s in enumerate(sample_data):
    # Resize probs to original image size
    h, w = s["orig"].shape[:2]
    probs_resized = np.stack([
        cv2.resize(s["probs"][c], (w, h)) for c in range(3)
    ])

    data_cols = [s["orig"]] + [probs_resized[c] for c in range(3)]

    for col, (data, cmap, title) in enumerate(zip(data_cols, cmaps, col_titles)):
        ax = axes[row][col]
        ax.imshow(data, cmap=cmap, vmin=0, vmax=1 if col > 0 else None)
        if row == 0:
            ax.set_title(title, color=TEXT, fontsize=10, pad=4)
        if col == 0:
            ax.set_ylabel(s["name"].replace("frame_", "#"), color=TEXT, fontsize=9)
        ax.axis("off")

plt.suptitle("Per-Class Probability Maps", color=TEXT, fontsize=14, fontweight="bold", y=1.01)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "probability_maps.png"), dpi=150, bbox_inches="tight", facecolor=BG)
plt.close()
print("Saved: probability_maps.png")

# ── 5. Summary card ───────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(8, 5))
fig.patch.set_facecolor(BG)
ax.set_facecolor(BG)
ax.axis("off")

metrics = [
    ("Mean Dice",          f"{np.mean(dice_scores):.4f}"),
    ("Mean IoU",           f"{np.mean(iou_scores):.4f}"),
    ("Pixel Accuracy",     f"{pixel_acc:.4f}"),
    ("Bone Dice",          f"{dice_scores[1]:.4f}"),
    ("Soft Tissue Dice",   f"{dice_scores[2]:.4f}"),
    ("Bone IoU",           f"{iou_scores[1]:.4f}"),
    ("Soft Tissue IoU",    f"{iou_scores[2]:.4f}"),
    ("Training Images",    f"{len(stems)}"),
]

ax.set_xlim(0, 1); ax.set_ylim(0, 1)
for i, (label, value) in enumerate(metrics):
    y = 0.92 - i * 0.11
    ax.text(0.05, y, label,  color="#666666", fontsize=13, va="center")
    ax.text(0.95, y, value,  color="#00897B",  fontsize=13, va="center",
            ha="right", fontweight="bold")
    ax.axhline(y - 0.05, color="#e0e0e0", linewidth=0.5)

ax.set_title("Model Performance Summary — Verdigris",
             color=TEXT, fontsize=15, fontweight="bold", pad=16)

plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "metrics_summary.png"), dpi=150, bbox_inches="tight", facecolor=BG)
plt.close()
print("Saved: metrics_summary.png")

print(f"\nAll charts saved to {OUT_DIR}/")
print("open slides/metrics/")
