# Verdigris — Ultrasound Bone Segmentation for Lumbar Puncture Guidance

Verdigris is a semantic segmentation pipeline for detecting bone and soft tissue in
ultrasound images, and for identifying safe needle insertion paths for lumbar puncture
procedures. It produces pixel-wise probability maps where bone regions are highlighted
in red and safe needle paths in green.

---

## Project Overview

| Item | Detail |
|---|---|
| Task | Semantic segmentation (3 classes) |
| Classes | `0 = background`, `1 = bone`, `2 = soft tissue` |
| Safe-path logic | Soft-tissue continuity OR separate labeled class (configurable) |
| Dataset size | ~1 800 images from 15 videos |
| Data sources | 5 human patients, 5 fox phantom, 5 simulator |
| Split | 9 train / 3 val / 3 test videos (stratified by source type) |
| Model | U-Net with ResNet-34 encoder (segmentation_models_pytorch) |
| Framework | PyTorch |
| Export | ONNX + TFLite |
| Loss | Dice + Cross-Entropy (configurable weights) |
| Labeling | Roboflow COCO / polygon format masks |

---

## Repository Layout

```
verdigris/
├── data/                        # Raw and processed data (not tracked by git)
│   ├── raw/
│   │   ├── human/               # Original video frames + Roboflow masks
│   │   │   ├── video_001/
│   │   │   │   ├── frames/      # JPEG/PNG frames
│   │   │   │   └── masks/       # PNG segmentation masks (0/1/2)
│   │   │   └── ...
│   │   ├── fox/
│   │   └── simulator/
│   └── processed/               # Output of prepare_data.py
│       ├── images/              # Flat image list
│       ├── masks/               # Corresponding masks
│       └── split.json           # Train/val/test assignment
├── checkpoints/                 # Saved model weights (not tracked)
├── src/
│   ├── __init__.py
│   ├── dataset.py               # PyTorch Dataset
│   ├── model.py                 # U-Net model definition
│   ├── losses.py                # Dice + CE combined loss
│   ├── train.py                 # Training loop
│   ├── evaluate.py              # Metrics + overlay visualisation
│   ├── export.py                # ONNX / TFLite export
│   └── utils.py                 # Helpers: overlay, splits, prob maps
├── scripts/
│   ├── prepare_data.py          # Organise raw frames + masks
│   └── split_data.py           # Generate stratified video split
├── config.yaml                  # All hyperparameters and paths
├── requirements.txt
└── README.md
```

---

## Setup

### 1. Clone and create environment

```bash
git clone <repo-url> verdigris
cd verdigris
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Prepare data

Export your dataset from Roboflow in **PNG mask** format (class index per pixel)
or in **COCO JSON** format, then place the raw frames and masks under `data/raw/`
following the layout above.

```bash
# Step 1 — reorganise raw Roboflow export into expected layout
python scripts/prepare_data.py \
    --roboflow-dir /path/to/roboflow_export \
    --output-dir data/raw

# Step 2 — generate train/val/test split JSON
python scripts/split_data.py \
    --data-dir data/raw \
    --output data/processed/split.json \
    --train-videos 9 \
    --val-videos 3 \
    --test-videos 3
```

### 3. Train

```bash
# Basic training run
python src/train.py --config config.yaml

# With Weights & Biases logging
python src/train.py --config config.yaml --wandb --wandb-project verdigris

# Override individual config values
python src/train.py --config config.yaml training.epochs=50 training.lr=3e-4
```

### 4. Evaluate

```bash
python src/evaluate.py \
    --config config.yaml \
    --checkpoint checkpoints/best_model.pth \
    --split test \
    --output-dir results/
```

### 5. Export

```bash
# Export to ONNX and TFLite
python src/export.py \
    --config config.yaml \
    --checkpoint checkpoints/best_model.pth \
    --output-dir exports/
```

---

## Configuration

All hyperparameters live in `config.yaml`. Key sections:

| Section | Key fields |
|---|---|
| `data` | `raw_dir`, `processed_dir`, `split_json`, `num_classes` |
| `model` | `encoder`, `encoder_weights`, `in_channels` |
| `training` | `epochs`, `lr`, `batch_size`, `early_stop_patience` |
| `loss` | `dice_weight`, `ce_weight`, `class_weights` |
| `augmentation` | flip, brightness, elastic deform toggles |
| `safe_path` | `mode` (`soft_tissue` or `labeled`) |
| `export` | `onnx_opset`, `tflite_quantize` |

---

## Class Conventions

| Index | Name | Visualisation |
|---|---|---|
| 0 | Background | Transparent |
| 1 | Bone | Red overlay |
| 2 | Soft tissue / safe path | Green overlay |

---

## Metrics

The evaluation script reports per-class and mean:

- **IoU** (Intersection over Union)
- **Dice coefficient** (F1 over pixels)
- **Pixel accuracy**

---

## Safe-Path Logic

Two modes are supported via `config.yaml → safe_path.mode`:

- `soft_tissue`: class 2 (soft tissue) is treated directly as the safe path. No
  additional processing is applied.
- `labeled`: an explicit fourth channel in the mask encodes a manually labeled
  safe corridor — set `num_classes = 4` in the config.

The `utils.py → generate_probability_map()` function can post-process the soft-tissue
probability map with a morphological continuity check to produce a refined safe-path
corridor at inference time.

---

## License

MIT
