"""Procedural mock datasets that mirror the *folder layouts and label names*
of the five real Kaggle datasets.

They exist for one purpose: to run the whole pipeline end to end (TACO
cropping, taxonomy mapping, de-duplication, leakage removal, training,
calibration, evaluation, the app) on a CPU in a couple of minutes, in CI
and on any laptop. Numbers obtained on mock data say nothing about real
waste images and are never reported as results.

Deliberate traps the pipeline must handle:
* TrashNet ships a resized and an upscaled copy of some images
  (near-duplicates that must share a split),
* RealWaste contains exact copies of TrashNet images (cross-dataset
  leakage that must be removed from external validation),
* one corrupted file and one tiny image that must be rejected.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import cv2
import numpy as np

# ------------------------------------------------------------------ styles
DOMAIN_STYLE = {
    "waste_segregation": {"bg": (205, 208, 214), "cast": (0.95, 0.98, 1.06), "noise": 4},
    "trashnet": {"bg": (246, 246, 246), "cast": (1.0, 1.0, 1.0), "noise": 2},
    "taco": {"bg": None, "cast": (1.04, 1.0, 0.92), "noise": 6},
    "realwaste": {"bg": (70, 72, 76), "cast": (1.08, 1.0, 0.9), "noise": 7},
    "garbage_classification": {"bg": "random", "cast": (1.0, 1.0, 1.0), "noise": 3},
}


def _background(size: int, domain: str, rng) -> np.ndarray:
    style = DOMAIN_STYLE[domain]
    if domain == "taco":
        base = np.array([95, 105, 70]) + rng.normal(0, 25, (size // 8, size // 8, 3))
        img = cv2.resize(base.astype(np.float32), (size, size), interpolation=cv2.INTER_CUBIC)
    elif style["bg"] == "random":
        img = np.ones((size, size, 3), np.float32) * rng.integers(150, 240, 3)
    else:
        img = np.ones((size, size, 3), np.float32) * np.array(style["bg"], np.float32)
        if domain == "realwaste":  # conveyor belt stripes
            img[:, :, :] -= (np.sin(np.arange(size) / 3.0)[None, :, None] > 0.7) * 15
    return img


def _finish(img: np.ndarray, domain: str, rng) -> np.ndarray:
    style = DOMAIN_STYLE[domain]
    img = img * np.array(style["cast"], np.float32)
    img = img + rng.normal(0, style["noise"], img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def _mask_shape(size: int, rng, kind: str) -> np.ndarray:
    mask = np.zeros((size, size), np.uint8)
    c = (size // 2 + int(rng.integers(-size // 10, size // 10 + 1)),
         size // 2 + int(rng.integers(-size // 10, size // 10 + 1)))
    s = size * rng.uniform(0.28, 0.4)
    if kind == "bottle":
        w, h = int(s * 0.45), int(s * 1.1)
        cv2.rectangle(mask, (c[0] - w, c[1] - h + w), (c[0] + w, c[1] + h), 255, -1)
        cv2.circle(mask, (c[0], c[1] - h + w), w, 255, -1)
        cv2.rectangle(mask, (c[0] - w // 3, c[1] - h - w // 2), (c[0] + w // 3, c[1] - h + w), 255, -1)
    elif kind == "rect":
        w, h = int(s * rng.uniform(0.8, 1.1)), int(s * rng.uniform(0.6, 0.9))
        box = cv2.boxPoints(((c[0], c[1]), (2 * w, 2 * h), float(rng.uniform(-25, 25)))).astype(np.int32)
        cv2.fillPoly(mask, [box], 255)
    elif kind == "blob":
        for _ in range(int(rng.integers(3, 7))):
            o = (c[0] + int(rng.normal(0, s * 0.35)), c[1] + int(rng.normal(0, s * 0.35)))
            cv2.circle(mask, o, int(s * rng.uniform(0.25, 0.5)), 255, -1)
    elif kind == "cylinder":
        w, h = int(s * 0.38), int(s * 0.95)
        box = cv2.boxPoints(((c[0], c[1]), (2 * w, 2 * h), float(rng.uniform(-60, 60)))).astype(np.int32)
        cv2.fillPoly(mask, [box], 255)
    elif kind == "shoe":
        cv2.ellipse(mask, c, (int(s * 1.1), int(s * 0.45)), float(rng.uniform(-15, 15)), 0, 360, 255, -1)
        cv2.ellipse(mask, (c[0] - int(s * 0.4), c[1] - int(s * 0.3)), (int(s * 0.45), int(s * 0.4)), 0, 0, 360, 255, -1)
    else:  # crumpled polygon
        pts = [(c[0] + int(s * r * np.cos(a)), c[1] + int(s * r * np.sin(a)))
               for a, r in zip(np.linspace(0, 2 * np.pi, 11)[:-1], rng.uniform(0.6, 1.2, 10))]
        cv2.fillPoly(mask, [np.array(pts, np.int32)], 255)
    return mask


def _texture(material: str, size: int, rng) -> tuple[np.ndarray, str, float]:
    """Return (texture image, mask kind, opacity)."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    noise = rng.normal(0, 1, (size, size, 1)).astype(np.float32)
    if material.startswith("plastic"):
        hue = rng.integers(0, 180)
        col = cv2.cvtColor(np.uint8([[[hue, 220, 230]]]), cv2.COLOR_HSV2RGB)[0, 0].astype(np.float32)
        tex = np.ones((size, size, 3), np.float32) * col * (0.85 + 0.15 * np.sin(xx / size * 6))[..., None]
        cv2.ellipse(tex, (size // 2 - size // 10, size // 2), (size // 30 + 1, size // 5), 0, 0, 360, (255, 255, 255), -1)
        if material == "plastic_bag":
            tex += 25 * np.sin((xx + yy) / 3.0)[..., None]
        return tex + 3 * noise, ("bottle" if material != "plastic_bag" else "poly"), 1.0
    if material == "paper":
        tex = np.ones((size, size, 3), np.float32) * np.array([232, 228, 214]) + 9 * noise
        for k in range(4):
            y = int(size * (0.35 + 0.08 * k))
            cv2.line(tex, (int(size * 0.3), y), (int(size * 0.7), y), (60, 60, 60), 1)
        return tex, "rect", 1.0
    if material == "cardboard":
        tex = np.ones((size, size, 3), np.float32) * np.array([165, 122, 72])
        tex += 18 * (np.sin(xx / 1.6) > 0)[..., None] + 6 * noise
        return tex, "rect", 1.0
    if material.startswith("glass"):
        tint = {"glass_brown": (120, 70, 30), "glass_green": (40, 140, 60), "glass_clear": (215, 230, 235)}.get(
            material, [(120, 70, 30), (40, 140, 60), (215, 230, 235)][int(rng.integers(0, 3))])
        tex = np.ones((size, size, 3), np.float32) * np.array(tint, np.float32)
        tex += 70 * np.exp(-((xx - size * 0.45) ** 2) / (2 * (size * 0.02) ** 2))[..., None]
        return tex, "bottle", 0.55
    if material == "metal":
        g = rng.uniform(150, 200)
        streak = cv2.blur(rng.normal(0, 25, (size, size)).astype(np.float32), (size // 4 + 1, 1))
        tex = np.ones((size, size, 3), np.float32) * g + streak[..., None]
        tex += 60 * np.exp(-((yy - size * 0.4) ** 2) / (2 * (size * 0.04) ** 2))[..., None]
        return tex, "cylinder", 1.0
    if material == "food":
        tex = np.zeros((size, size, 3), np.float32)
        for _ in range(12):
            col = [(120, 70, 30), (200, 120, 40), (170, 40, 30), (90, 140, 50)][int(rng.integers(0, 4))]
            cv2.circle(tex, (int(rng.integers(0, size)), int(rng.integers(0, size))), int(size * 0.12), col, -1)
        return cv2.GaussianBlur(tex, (0, 0), 1.5) + 10 * noise, "blob", 1.0
    if material == "leaf":
        tex = np.ones((size, size, 3), np.float32) * np.array([60, 130, 45]) + 12 * noise
        for k in range(-3, 4):
            cv2.line(tex, (size // 2, size // 2), (size // 2 + k * size // 8, 0), (110, 170, 80), 1)
        return tex, "blob", 1.0
    if material == "wood":
        tex = np.ones((size, size, 3), np.float32) * np.array([150, 100, 55])
        tex += 25 * np.sin(yy / 2.5 + 3 * np.sin(xx / 15))[..., None] + 5 * noise
        return tex, "rect", 1.0
    if material == "trash":
        tex = np.zeros((size, size, 3), np.float32)
        for _ in range(20):
            x0, y0 = int(rng.integers(0, size)), int(rng.integers(0, size))
            cv2.rectangle(tex, (x0, y0), (x0 + size // 8, y0 + size // 10), [int(v) for v in rng.integers(0, 255, 3)], -1)
        return tex, "poly", 1.0
    if material == "cigarette":
        tex = np.ones((size, size, 3), np.float32) * 240
        tex[:, : size // 3] = (210, 140, 60)
        return tex, "cylinder", 1.0
    if material == "battery":
        tex = np.ones((size, size, 3), np.float32) * np.array([25, 30, 45])
        tex[:, size // 2 - size // 12: size // 2 + size // 12] = (200, 120, 40)
        tex[: size // 6] = (200, 200, 205)
        return tex, "cylinder", 1.0
    if material == "ewaste":
        tex = np.ones((size, size, 3), np.float32) * np.array([30, 110, 50])
        for k in range(0, size, max(4, size // 12)):
            cv2.line(tex, (k, 0), (k, size), (210, 180, 60), 1)
        for _ in range(4):
            x0, y0 = int(rng.integers(0, size - 12)), int(rng.integers(0, size - 12))
            cv2.rectangle(tex, (x0, y0), (x0 + size // 8, y0 + size // 8), (15, 15, 15), -1)
        return tex, "rect", 1.0
    if material == "textile":
        c1, c2 = rng.integers(40, 230, 3), rng.integers(40, 230, 3)
        check = ((xx // 6 + yy // 6) % 2)[..., None]
        tex = check * c1 + (1 - check) * c2 + 15 * np.sin(xx / 1.2)[..., None]
        return tex.astype(np.float32), "poly", 1.0
    if material == "shoe":
        tex = np.ones((size, size, 3), np.float32) * np.array([40, 35, 35])
        tex[int(size * 0.62):] = (235, 235, 235)
        for k in range(5):
            cv2.line(tex, (int(size * 0.35), int(size * (0.35 + 0.04 * k))), (int(size * 0.55), int(size * (0.35 + 0.04 * k))),
                     (230, 230, 230), 1)
        return tex, "shoe", 1.0
    raise KeyError(material)


def render(material: str, domain: str, size: int, rng) -> np.ndarray:
    bg = _background(size, domain, rng)
    tex, kind, opacity = _texture(material, size, rng)
    mask = (_mask_shape(size, rng, kind).astype(np.float32) / 255.0)[..., None] * opacity
    img = bg * (1 - mask) + tex * mask
    return _finish(img, domain, rng)


def _save(img: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])


FOLDER_DATASETS = {
    "waste_segregation": ("Images/{split}", {
        "food_waste": "food", "leaf_waste": "leaf", "paper_waste": "paper", "wood_waste": "wood",
        "ewaste": "ewaste", "metal_cans": "metal", "plastic_bags": "plastic_bag", "plastic_bottles": "plastic_bottle"}),
    "trashnet": ("dataset-resized", {
        "cardboard": "cardboard", "glass": "glass", "metal": "metal", "paper": "paper",
        "plastic": "plastic_bottle", "trash": "trash"}),
    "realwaste": ("realwaste-main/RealWaste", {
        "Cardboard": "cardboard", "Food Organics": "food", "Glass": "glass", "Metal": "metal",
        "Miscellaneous Trash": "trash", "Paper": "paper", "Plastic": "plastic_bag", "Textile Trash": "textile",
        "Vegetation": "leaf"}),
    "garbage_classification": ("garbage_classification", {
        "battery": "battery", "biological": "food", "brown-glass": "glass_brown", "cardboard": "cardboard",
        "clothes": "textile", "green-glass": "glass_green", "metal": "metal", "paper": "paper",
        "plastic": "plastic_bottle", "shoes": "shoe", "trash": "trash", "white-glass": "glass_clear"}),
}

TACO_CATEGORIES = [
    ("Clear plastic bottle", "Bottle", "plastic_bottle"), ("Plastic film", "Plastic bag & wrapper", "plastic_bag"),
    ("Corrugated carton", "Carton", "cardboard"), ("Normal paper", "Paper", "paper"),
    ("Glass bottle", "Bottle", "glass"), ("Drink can", "Can", "metal"), ("Food waste", "Food waste", "food"),
    ("Cigarette", "Cigarette", "cigarette"), ("Battery", "Battery", "battery"), ("Shoe", "Shoe", "shoe"),
    ("Rope & strings", "Rope & strings", "textile"), ("Unlabeled litter", "Unlabeled litter", "trash"),
]


def make_mock_datasets(root: str | Path, per_class: int = 24, size: int = 96, taco_photos: int = 90,
                       seed: int = 0) -> Path:
    root = Path(root)
    if root.exists():
        shutil.rmtree(root)
    rng = np.random.default_rng(seed)
    counts = {"waste_segregation": per_class, "trashnet": per_class,
              "realwaste": max(8, per_class // 2), "garbage_classification": max(8, per_class // 2)}

    for ds, (layout, classes) in FOLDER_DATASETS.items():
        for folder, material in classes.items():
            for i in range(counts[ds]):
                split = "train" if i < int(counts[ds] * 0.8) else "val"
                sub = layout.format(split=split)
                _save(render(material, ds, size, rng), root / ds / sub / folder / f"{folder[:4]}_{i:04d}.jpg")

    # Trap 1: TrashNet near-duplicates (an upscaled "original" copy of some images).
    for cls in FOLDER_DATASETS["trashnet"][1]:
        src_dir = root / "trashnet" / "dataset-resized" / cls
        for src in sorted(src_dir.glob("*.jpg"))[:3]:
            img = cv2.imread(str(src))
            big = cv2.resize(img, (size * 2, size * 2), interpolation=cv2.INTER_CUBIC)
            dst = root / "trashnet" / "dataset-original" / cls / src.name
            dst.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(dst), big, [cv2.IMWRITE_JPEG_QUALITY, 85])
    # Trap 2: exact TrashNet copies inside RealWaste (external leakage).
    for k, src in enumerate(sorted((root / "trashnet" / "dataset-resized" / "plastic").glob("*.jpg"))[:3]):
        shutil.copy(src, root / "realwaste" / "realwaste-main" / "RealWaste" / "Plastic" / f"leaked_{k}.jpg")
    # Trap 3: a corrupted file and a tiny image.
    (root / "trashnet" / "dataset-resized" / "paper" / "corrupted.jpg").write_bytes(b"\xff\xd8\xff\xe0 not really a jpeg")
    _save(np.full((12, 12, 3), 128, np.uint8), root / "trashnet" / "dataset-resized" / "glass" / "tiny.jpg")

    # TACO: photos with several objects + COCO annotations.
    photo = size * 3
    cats = [{"id": i + 1, "name": n, "supercategory": s} for i, (n, s, _) in enumerate(TACO_CATEGORIES)]
    images, anns = [], []
    ann_id = 1
    for pid in range(taco_photos):
        canvas = _background(photo, "taco", rng)
        file_name = f"batch_{pid % 3 + 1}/{pid:06d}.jpg"
        slots = [(0, 0), (photo // 2, 0), (0, photo // 2), (photo // 2, photo // 2)]
        for slot in rng.choice(4, size=int(rng.integers(2, 4)), replace=False):
            cat_idx = int((pid * 3 + slot) % len(TACO_CATEGORIES))
            obj_size = photo // 2
            obj = render(TACO_CATEGORIES[cat_idx][2], "taco", obj_size, rng).astype(np.float32)
            x0, y0 = slots[slot]
            canvas[y0:y0 + obj_size, x0:x0 + obj_size] = obj
            m = int(obj_size * 0.18)
            anns.append({"id": ann_id, "image_id": pid, "category_id": cat_idx + 1,
                         "bbox": [x0 + m, y0 + m, obj_size - 2 * m, obj_size - 2 * m], "iscrowd": 0,
                         "area": float((obj_size - 2 * m) ** 2)})
            ann_id += 1
        _save(_finish(canvas, "taco", rng), root / "taco" / "data" / file_name)
        images.append({"id": pid, "file_name": file_name, "width": photo, "height": photo})
    with open(root / "taco" / "data" / "annotations.json", "w", encoding="utf-8") as fh:
        json.dump({"images": images, "annotations": anns, "categories": cats}, fh)
    return root
