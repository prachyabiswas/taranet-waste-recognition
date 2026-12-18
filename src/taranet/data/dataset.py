"""PyTorch datasets built from the prepared manifest.

* ``PairedTrainDataset`` returns the clean view I_c and a degraded view I_d
  of the *same* augmented image (proposal Step 6): the geometric / colour
  augmentation is applied once, then degradations are applied on top, so
  the consistency loss (Step 8) compares two views with identical content.
* ``OutlierDataset`` serves reserved out-of-taxonomy images for the
  unknown-waste simulation (Step 11).
* ``EvalDataset`` serves deterministic views, optionally with one fixed
  degradation at a fixed severity (robustness evaluation, Step 15).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset, WeightedRandomSampler
from torchvision.transforms import v2 as T

from .degradations import RandomDegrader, apply_degradation
from .label_space import LabelSpace

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def load_image(path: str) -> Image.Image:
    img = Image.open(path)
    img = ImageOps.exif_transpose(img)
    return img.convert("RGB")


def to_tensor(arr: np.ndarray) -> torch.Tensor:
    t = torch.from_numpy(np.ascontiguousarray(arr)).permute(2, 0, 1).float().div_(255.0)
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    return (t - mean) / std


def denormalize(t: torch.Tensor) -> np.ndarray:
    mean = torch.tensor(IMAGENET_MEAN, device=t.device).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=t.device).view(3, 1, 1)
    x = (t * std + mean).clamp(0, 1)
    return (x.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)


def train_transform(size: int, strong: bool = True) -> T.Compose:
    ops = [T.RandomResizedCrop(size, scale=(0.5, 1.0), antialias=True), T.RandomHorizontalFlip()]
    if strong:
        ops += [T.RandomApply([T.RandomRotation(15)], p=0.3),
                T.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15, hue=0.02)]
    return T.Compose(ops)


def eval_transform(size: int) -> T.Compose:
    return T.Compose([T.Resize(size, antialias=True), T.CenterCrop(size)])


def _targets(df: pd.DataFrame, label_space: LabelSpace) -> tuple[np.ndarray, np.ndarray]:
    target = np.array([label_space.target_index(r.dataset, r.source_label_norm, r.coarse) for r in df.itertuples()],
                      dtype=np.int64)
    coarse = np.array([label_space.coarse_index(c) for c in df["coarse"]], dtype=np.int64)
    return target, coarse


class PairedTrainDataset(Dataset):
    def __init__(self, df: pd.DataFrame, label_space: LabelSpace, domains: list[str], size: int,
                 use_degradation: bool = True, degradation_ops: list[str] | None = None, max_ops: int = 2,
                 seed: int = 0):
        self.df = df.reset_index(drop=True)
        self.paths = self.df["path"].tolist()
        self.targets, self.coarse = _targets(self.df, label_space)
        dom_index = {d: i for i, d in enumerate(domains)}
        self.domains = np.array([dom_index.get(d, -1) for d in self.df["domain"]], dtype=np.int64)
        self.transform = train_transform(size)
        self.use_degradation = use_degradation
        self.degrader = RandomDegrader(degradation_ops, max_ops=max_ops)
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, i: int) -> dict:
        rng = np.random.default_rng([self.seed, self.epoch, i, int(torch.randint(0, 2**31 - 1, (1,)))])
        clean = np.array(self.transform(load_image(self.paths[i])), dtype=np.uint8)
        degraded = self.degrader(clean, rng) if self.use_degradation else clean
        return {"image": to_tensor(clean), "image_deg": to_tensor(degraded),
                "target": int(self.targets[i]), "coarse": int(self.coarse[i]), "domain": int(self.domains[i])}


class OutlierDataset(Dataset):
    def __init__(self, df: pd.DataFrame, size: int):
        self.paths = df["path"].tolist()
        self.transform = train_transform(size)

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int) -> dict:
        arr = np.array(self.transform(load_image(self.paths[i])), dtype=np.uint8)
        return {"image": to_tensor(arr)}


class EvalDataset(Dataset):
    def __init__(self, df: pd.DataFrame, label_space: LabelSpace, size: int, degradation: str | None = None,
                 severity: int = 3, seed: int = 1234):
        self.df = df.reset_index(drop=True)
        self.paths = self.df["path"].tolist()
        self.targets, self.coarse = _targets(self.df, label_space)
        self.transform = eval_transform(size)
        self.degradation = degradation
        self.severity = severity
        self.seed = seed

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, i: int) -> dict:
        arr = np.array(self.transform(load_image(self.paths[i])), dtype=np.uint8)
        if self.degradation:
            rng = np.random.default_rng([self.seed, i])
            arr = apply_degradation(arr, self.degradation, self.severity, rng)
        return {"image": to_tensor(arr), "target": int(self.targets[i]), "coarse": int(self.coarse[i]), "index": i}


def balanced_sampler(df: pd.DataFrame, mode: str = "sqrt", num_samples: int | None = None,
                     seed: int = 0) -> WeightedRandomSampler | None:
    """Class re-weighting: 'sqrt' samples class c with weight 1/sqrt(n_c) per image."""
    if mode in (None, "none"):
        return None
    counts = df["coarse"].value_counts()
    power = {"sqrt": 0.5, "balanced": 1.0}[mode]
    weights = df["coarse"].map(lambda c: 1.0 / counts[c] ** power).to_numpy(dtype=np.float64).copy()
    gen = torch.Generator().manual_seed(seed)
    return WeightedRandomSampler(torch.from_numpy(weights), num_samples=num_samples or len(df), replacement=True,
                                 generator=gen)
