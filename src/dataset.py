import os, random
import numpy as np
import cv2
import torch
from torch.utils.data import Dataset, DataLoader
import albumentations as A
from albumentations.pytorch import ToTensorV2

IMG_SIZE = 512


def get_transforms(augment: bool) -> A.Compose:
    base = [
        A.Resize(IMG_SIZE, IMG_SIZE),
        A.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ToTensorV2(),
    ]
    aug = [
        A.Resize(IMG_SIZE, IMG_SIZE),
        A.HorizontalFlip(p=0.5),
        A.RandomBrightnessContrast(p=0.5),
        A.GaussNoise(p=0.3),
        A.ElasticTransform(p=0.2),
        A.Rotate(limit=15, p=0.4),
        A.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ToTensorV2(),
    ]
    return A.Compose(aug if augment else base)


class UltrasoundDataset(Dataset):
    def __init__(self, image_paths: list, mask_paths: list, augment: bool = False):
        self.image_paths = image_paths
        self.mask_paths  = mask_paths
        self.transform   = get_transforms(augment)

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img  = cv2.cvtColor(cv2.imread(self.image_paths[idx]), cv2.COLOR_BGR2RGB)
        mask = cv2.imread(self.mask_paths[idx], cv2.IMREAD_GRAYSCALE)
        out  = self.transform(image=img, mask=mask)
        return out["image"].float(), out["mask"].long()


def build_dataloaders(images_dir: str, masks_dir: str, val_split: float = 0.2,
                      batch_size: int = 2, seed: int = 42):
    stems = sorted(os.path.splitext(f)[0]
                   for f in os.listdir(images_dir) if f.endswith(".png"))
    image_paths = [os.path.join(images_dir, s + ".png") for s in stems]
    mask_paths  = [os.path.join(masks_dir,  s + ".png") for s in stems]

    indices = list(range(len(stems)))
    random.seed(seed)
    random.shuffle(indices)
    n_val   = max(1, int(len(stems) * val_split))
    train_idx, val_idx = indices[n_val:], indices[:n_val]

    train_ds = UltrasoundDataset([image_paths[i] for i in train_idx],
                                  [mask_paths[i]  for i in train_idx], augment=True)
    val_ds   = UltrasoundDataset([image_paths[i] for i in val_idx],
                                  [mask_paths[i]  for i in val_idx],  augment=False)

    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True,  num_workers=0)
    val_dl   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False, num_workers=0)
    return train_dl, val_dl
