"""Data loading for the Intel Image Classification dataset (6 natural-scene classes).

Expected layout (as downloaded from Kaggle `puneet6008/intel-image-classification`):

    <root>/seg_train/seg_train/<class>/*.jpg
    <root>/seg_test/seg_test/<class>/*.jpg

A flat layout (<root>/train/<class>, <root>/test/<class>) is also accepted.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
KAGGLE_HANDLE = "puneet6008/intel-image-classification"


def train_transform(size: int = 150) -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize((size, size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def eval_transform(size: int = 150) -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def download_intel() -> Path:
    """Download the dataset with kagglehub (works on Kaggle, and on Colab/locally with Kaggle credentials)."""
    import kagglehub  # imported lazily so tests do not need it

    return Path(kagglehub.dataset_download(KAGGLE_HANDLE))


def resolve_dirs(root: str | Path) -> tuple[Path, Path]:
    root = Path(root)
    candidates = [
        (root / "seg_train" / "seg_train", root / "seg_test" / "seg_test"),
        (root / "seg_train", root / "seg_test"),
        (root / "train", root / "test"),
    ]
    for tr, te in candidates:
        if tr.is_dir() and te.is_dir():
            return tr, te
    raise FileNotFoundError(
        f"Could not find train/test folders under {root}. "
        "Expected seg_train/seg_train and seg_test/seg_test (Kaggle layout)."
    )


@dataclass
class Loaders:
    train: DataLoader
    val: DataLoader
    test: DataLoader
    classes: list[str]
    sizes: dict[str, int]


def make_loaders(root: str | Path, batch_size: int = 64, val_frac: float = 0.15,
                 size: int = 150, seed: int = 42, num_workers: int = 2) -> Loaders:
    train_dir, test_dir = resolve_dirs(root)
    # Two views of the same folder so validation images are not augmented.
    train_full = datasets.ImageFolder(train_dir, transform=train_transform(size))
    val_full = datasets.ImageFolder(train_dir, transform=eval_transform(size))
    test_ds = datasets.ImageFolder(test_dir, transform=eval_transform(size))
    if test_ds.classes != train_full.classes:
        raise ValueError(f"Class mismatch: {train_full.classes} vs {test_ds.classes}")

    n = len(train_full)
    n_val = max(1, int(round(n * val_frac)))
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(seed)).tolist()
    val_idx, train_idx = perm[:n_val], perm[n_val:]

    pin = torch.cuda.is_available()
    kw = dict(batch_size=batch_size, num_workers=num_workers, pin_memory=pin)
    return Loaders(
        train=DataLoader(Subset(train_full, train_idx), shuffle=True, **kw),
        val=DataLoader(Subset(val_full, val_idx), shuffle=False, **kw),
        test=DataLoader(test_ds, shuffle=False, **kw),
        classes=train_full.classes,
        sizes={"train": len(train_idx), "val": len(val_idx), "test": len(test_ds)},
    )
