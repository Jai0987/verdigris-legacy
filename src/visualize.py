"""
Generate slide-ready visuals.
  - Individual: original (top) / prediction (bottom) per image
  - Collective: N random samples in columns, 2 rows

Usage:
    python -m src.visualize
    python -m src.visualize --n 5 --seed 7
"""

import argparse, os, random
import cv2
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

BG    = "white"
RED   = (0, 0.54, 0.48)   # teal
GREEN = (0.26, 0.63, 0.28) # green

parser = argparse.ArgumentParser()
parser.add_argument("--n",    type=int, default=5)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--out",  default="slides")
args = parser.parse_args()

random.seed(args.seed)
os.makedirs(os.path.join(args.out, "individual"), exist_ok=True)

def load_rgb(path):
    return cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)

def add_legend(fig):
    fig.legend(
        handles=[mpatches.Patch(color=RED,   label="Bone (unsafe)"),
                 mpatches.Patch(color=GREEN, label="Safe needle path")],
        loc="lower center", ncol=2, fontsize=10,
        framealpha=0.3, facecolor="#333", edgecolor="none",
        labelcolor="#1a1a1a", bbox_to_anchor=(0.5, 0.0),
    )

# Matching pairs
common = sorted(
    set(os.listdir("data/images")) & set(os.listdir("results"))
)
common = [f for f in common if f.endswith(".png")]
assert common, "No matching files found in data/images/ and results/"

# ── Individual cards ─────────────────────────────────────────────────────────
print("Generating individual cards...")
for fname in common:
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(5, 9))
    fig.patch.set_facecolor(BG)
    ax1.imshow(load_rgb(os.path.join("data/images", fname)))
    ax2.imshow(load_rgb(os.path.join("results",     fname)))
    ax1.set_title("Original",         color="#1a1a1a", fontsize=11, pad=6)
    ax2.set_title("Model Prediction", color="#1a1a1a", fontsize=11, pad=6)
    for ax in [ax1, ax2]:
        ax.axis("off")
    add_legend(fig)
    plt.tight_layout(rect=[0, 0.05, 1, 1])
    plt.savefig(os.path.join(args.out, "individual", fname),
                dpi=150, bbox_inches="tight", facecolor=BG)
    plt.close()
    print(f"  {fname}")

# ── Collective grid ───────────────────────────────────────────────────────────
selected = sorted(random.sample(common, min(args.n, len(common))))
print(f"\nGenerating collective grid: {selected}")

fig, axes = plt.subplots(2, len(selected), figsize=(len(selected) * 4, 8))
fig.patch.set_facecolor(BG)

for i, fname in enumerate(selected):
    axes[0][i].imshow(load_rgb(os.path.join("data/images", fname)))
    axes[1][i].imshow(load_rgb(os.path.join("results",     fname)))
    axes[0][i].set_title(fname.replace("frame_", "#").replace(".png", ""),
                         color="#1a1a1a", fontsize=9, pad=4)
    for row in range(2):
        axes[row][i].axis("off")

axes[0][0].set_ylabel("Original",   color="#1a1a1a", fontsize=12, labelpad=8)
axes[1][0].set_ylabel("Prediction", color="#1a1a1a", fontsize=12, labelpad=8)
for ax in [axes[0][0], axes[1][0]]:
    ax.yaxis.set_visible(True)
    ax.tick_params(left=False, labelleft=False)

add_legend(fig)
plt.suptitle("Ultrasound Bone Segmentation — Verdigris",
             color="#1a1a1a", fontsize=13, fontweight="bold", y=1.01)
plt.tight_layout(rect=[0, 0.05, 1, 1])

out = os.path.join(args.out, "collective_grid.png")
plt.savefig(out, dpi=150, bbox_inches="tight", facecolor=BG)
plt.close()
print(f"Saved: {out}")
