"""
Train the segmentation model.

Usage:
    python -m src.train
    python -m src.train --epochs 100 --batch_size 4
"""

import argparse, os
import numpy as np
import torch
import torch.nn as nn
import segmentation_models_pytorch as smp

from src.dataset import build_dataloaders
from src.model import get_model

DEVICE      = "mps" if torch.backends.mps.is_available() else "cpu"
CHECKPOINT  = "checkpoints/best.pth"
IMAGES_DIR  = "data/images"
MASKS_DIR   = "data/masks"


def dice_score(preds, targets, num_classes=3, eps=1e-6):
    scores = []
    for c in range(num_classes):
        p = (preds == c).float()
        t = (targets == c).float()
        scores.append((2 * (p * t).sum() + eps) / (p.sum() + t.sum() + eps))
    return torch.stack(scores).mean().item()


def train(epochs: int, batch_size: int, lr: float):
    print(f"Device: {DEVICE}")
    train_dl, val_dl = build_dataloaders(IMAGES_DIR, MASKS_DIR, batch_size=batch_size)
    print(f"Train: {len(train_dl.dataset)} | Val: {len(val_dl.dataset)}")

    model     = get_model().to(DEVICE)
    weights   = torch.tensor([0.5, 2.0, 1.5]).to(DEVICE)
    ce_loss   = nn.CrossEntropyLoss(weight=weights)
    dice_loss = smp.losses.DiceLoss(mode="multiclass", classes=3)
    criterion = lambda logits, masks: 0.5 * ce_loss(logits, masks) + 0.5 * dice_loss(logits, masks)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)

    os.makedirs("checkpoints", exist_ok=True)
    best_dice = 0.0

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = sum(
            _step(model, imgs, masks, criterion, optimizer)
            for imgs, masks in train_dl
        ) / len(train_dl)

        model.eval()
        val_loss = val_dice = 0.0
        with torch.no_grad():
            for imgs, masks in val_dl:
                imgs, masks = imgs.to(DEVICE), masks.to(DEVICE)
                logits   = model(imgs)
                val_loss += criterion(logits, masks).item()
                val_dice += dice_score(logits.argmax(1), masks)
        val_loss /= len(val_dl)
        val_dice /= len(val_dl)
        scheduler.step()

        improved = val_dice > best_dice
        print(f"Epoch {epoch:3d}/{epochs} | "
              f"train: {train_loss:.4f} | val: {val_loss:.4f} | dice: {val_dice:.4f}"
              + (" ← best" if improved else ""))
        if improved:
            best_dice = val_dice
            torch.save(model.state_dict(), CHECKPOINT)

    print(f"\nBest val Dice: {best_dice:.4f} → {CHECKPOINT}")


def _step(model, imgs, masks, criterion, optimizer):
    imgs, masks = imgs.to(DEVICE), masks.to(DEVICE)
    optimizer.zero_grad()
    loss = criterion(model(imgs), masks)
    loss.backward()
    optimizer.step()
    return loss.item()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs",     type=int,   default=50)
    parser.add_argument("--batch_size", type=int,   default=2)
    parser.add_argument("--lr",         type=float, default=1e-4)
    args = parser.parse_args()
    train(args.epochs, args.batch_size, args.lr)
