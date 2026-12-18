"""Turn TACO (a COCO-format *detection* dataset) into classification samples.

TACO photos contain several litter objects each, annotated with bounding
boxes. For TaraNet every annotated object becomes one classification crop:

* the box is padded with some context (``context_pad``) because material
  cues often sit at the object edge,
* tiny boxes are skipped (``min_box_side``) because a 15-pixel crop carries
  no reliable material information,
* EXIF orientation is applied the way the TACO reference loader does it,
  with a fallback when the box does not fit the rotated image,
* all crops from one photo share a ``group`` id so they always land in the
  same train / val / test split (they share background, lighting and
  camera; splitting them would leak information).
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageOps

from .taxonomy import normalize


def find_annotations(root: str | Path) -> Path:
    root = Path(root)
    candidates = sorted(root.rglob("annotations.json"))
    if not candidates:
        raise FileNotFoundError(f"No annotations.json found under TACO root {root}")
    # Prefer the official full annotation file (data/annotations.json).
    candidates.sort(key=lambda p: (0 if p.parent.name == "data" else 1, len(p.parts)))
    return candidates[0]


def _safe_name(text: str) -> str:
    return normalize(text) or "unnamed"


def _box_fits(box: tuple[float, float, float, float], width: int, height: int, tol: float = 2.0) -> bool:
    x, y, w, h = box
    return x >= -tol and y >= -tol and x + w <= width + tol and y + h <= height + tol


def crop_taco(root: str | Path, out_dir: str | Path, context_pad: float = 0.15, min_box_side: int = 40,
              max_side: int = 512) -> tuple[list[dict], dict]:
    ann_path = find_annotations(root)
    base = ann_path.parent
    with open(ann_path, "r", encoding="utf-8") as fh:
        coco = json.load(fh)

    out_dir = Path(out_dir)
    cats = {c["id"]: c["name"] for c in coco["categories"]}
    images = {im["id"]: im for im in coco["images"]}
    by_image: dict[int, list[dict]] = defaultdict(list)
    for ann in coco["annotations"]:
        by_image[ann["image_id"]].append(ann)

    records: list[dict] = []
    stats = Counter()
    for image_id in sorted(by_image):
        meta = images.get(image_id)
        if meta is None:
            stats["missing_image_meta"] += 1
            continue
        img_path = base / meta["file_name"]
        if not img_path.exists():
            stats["missing_image_file"] += 1
            continue
        try:
            raw = Image.open(img_path)
            raw.load()
        except Exception:  # corrupted file
            stats["unreadable_image"] += 1
            continue
        rotated = ImageOps.exif_transpose(raw)

        for ann in by_image[image_id]:
            x, y, w, h = [float(v) for v in ann["bbox"]]
            if min(w, h) < min_box_side:
                stats["skipped_small_box"] += 1
                continue
            img = rotated if _box_fits((x, y, w, h), *rotated.size) else raw
            if not _box_fits((x, y, w, h), *img.size):
                stats["skipped_box_outside_image"] += 1
                continue
            pad_w, pad_h = w * context_pad, h * context_pad
            left = max(0, int(x - pad_w))
            top = max(0, int(y - pad_h))
            right = min(img.size[0], int(x + w + pad_w))
            bottom = min(img.size[1], int(y + h + pad_h))
            crop = img.crop((left, top, right, bottom)).convert("RGB")
            if max(crop.size) > max_side:
                crop.thumbnail((max_side, max_side), Image.BICUBIC)
            cat_name = cats.get(ann["category_id"], "unknown_category")
            dest = out_dir / _safe_name(cat_name) / f"img{image_id}_ann{ann['id']}.jpg"
            dest.parent.mkdir(parents=True, exist_ok=True)
            crop.save(dest, quality=95)
            records.append({
                "path": str(dest),
                "source_label": cat_name,
                "group_key": f"taco_photo_{image_id}",
                "orig_path": str(img_path),
            })
            stats["crops"] += 1
    stats["photos_with_annotations"] = len(by_image)
    return records, dict(stats)
