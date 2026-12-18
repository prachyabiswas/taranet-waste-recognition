"""Discover images and their raw labels in folder-structured datasets.

Kaggle copies of these datasets are laid out inconsistently
(``dataset-resized/cardboard``, ``realwaste-main/RealWaste/Glass``,
``train/food_waste``, ...). The raw label of an image is the nearest
ancestor folder below the dataset root whose name is not a generic
container name such as ``train`` or ``images``.
"""

from __future__ import annotations

import os
from pathlib import Path

from .taxonomy import normalize

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

GENERIC_DIRS = {
    "train", "training", "val", "valid", "validation", "test", "testing", "images", "image",
    "imgs", "img", "data", "dataset", "datasets", "dataset_resized", "dataset_original",
    "resized", "original", "raw", "all", "samples", "pictures", "photos",
}


def is_image(path: str | Path) -> bool:
    name = os.path.basename(str(path))
    return not name.startswith("._") and Path(name).suffix.lower() in IMAGE_EXTS


def label_from_path(path: Path, root: Path, extra_generic: set[str] | None = None) -> str | None:
    generic = GENERIC_DIRS | {normalize(root.name)} | (extra_generic or set())
    rel_parts = path.relative_to(root).parts[:-1]  # folders only
    for folder in reversed(rel_parts):
        norm = normalize(folder)
        if not norm or norm in generic or norm.endswith("_main") or "macosx" in norm:
            continue
        return folder
    return None


def discover_folder_dataset(root: str | Path, dataset_name: str) -> tuple[list[dict], dict]:
    """Return ``(records, stats)``; each record has ``path`` and ``source_label``."""
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(f"Dataset root for {dataset_name!r} does not exist: {root}")
    records: list[dict] = []
    skipped_no_label = 0
    extra_generic = {normalize(dataset_name)}
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if "MACOSX" not in d and not d.startswith("."))
        for fname in sorted(filenames):
            if not is_image(fname):
                continue
            path = Path(dirpath) / fname
            label = label_from_path(path, root, extra_generic)
            if label is None:
                skipped_no_label += 1
                continue
            records.append({"path": str(path), "source_label": label})
    return records, {"found": len(records), "skipped_no_label": skipped_no_label}
