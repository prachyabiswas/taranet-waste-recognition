"""Realistic visual degradations (proposal Step 5 for training, Step 15 for evaluation).

Waste on a sorting line is dirty, crushed, half covered, badly lit and
motion-blurred. Each operation below takes an RGB ``uint8`` array and a
severity level 1-5 (in the spirit of ImageNet-C, Hendrycks & Dietterich
2019) and returns a degraded ``uint8`` array of the same shape.

Training samples 1-2 random operations at random severities to build the
degraded view I_d paired with the clean view I_c (Step 6 / Step 8).
Evaluation applies one fixed operation at a fixed severity with a fixed
per-image seed, so robustness numbers are exactly reproducible.
"""

from __future__ import annotations

from typing import Callable

import cv2
import numpy as np


def _scale(img: np.ndarray) -> float:
    """Blur radii etc. are defined for 224 px images; rescale for other sizes."""
    return max(img.shape[:2]) / 224.0


def _clip(x: np.ndarray) -> np.ndarray:
    return np.clip(x, 0, 255).astype(np.uint8)


def gaussian_blur(img, severity, rng):
    sigma = [0.8, 1.3, 1.9, 2.6, 3.5][severity - 1] * _scale(img)
    return cv2.GaussianBlur(img, (0, 0), sigmaX=sigma)


def motion_blur(img, severity, rng):
    length = int(round([5, 9, 13, 17, 23][severity - 1] * _scale(img)))
    length = max(3, length | 1)
    kernel = np.zeros((length, length), np.float32)
    kernel[length // 2, :] = 1.0
    angle = float(rng.uniform(0, 180))
    rot = cv2.getRotationMatrix2D((length / 2 - 0.5, length / 2 - 0.5), angle, 1.0)
    kernel = cv2.warpAffine(kernel, rot, (length, length))
    kernel /= max(kernel.sum(), 1e-6)
    return cv2.filter2D(img, -1, kernel)


def gaussian_noise(img, severity, rng):
    std = [0.04, 0.06, 0.08, 0.10, 0.13][severity - 1] * 255
    return _clip(img.astype(np.float32) + rng.normal(0, std, img.shape))


def low_illumination(img, severity, rng):
    gain = [0.60, 0.45, 0.35, 0.25, 0.18][severity - 1]
    gamma = [1.1, 1.25, 1.4, 1.6, 1.8][severity - 1]
    x = (img.astype(np.float32) / 255.0) ** gamma * gain
    # Dark images are also noisy (sensor noise is amplified).
    x = x + rng.normal(0, 0.01 * severity, img.shape)
    return _clip(x * 255)


def overexposure(img, severity, rng):
    gain = [1.25, 1.45, 1.7, 2.0, 2.4][severity - 1]
    return _clip(img.astype(np.float32) * gain + 10 * severity)


def partial_occlusion(img, severity, rng):
    out = img.copy()
    h, w = img.shape[:2]
    target = [0.08, 0.15, 0.22, 0.30, 0.40][severity - 1] * h * w
    covered = 0.0
    while covered < target:
        rh = int(rng.uniform(0.15, 0.5) * h)
        rw = int(rng.uniform(0.15, 0.5) * w)
        y0, x0 = int(rng.integers(0, h - rh + 1)), int(rng.integers(0, w - rw + 1))
        colour = rng.integers(0, 256, 3)
        patch = np.ones((rh, rw, 3), np.float32) * colour + rng.normal(0, 18, (rh, rw, 3))
        out[y0:y0 + rh, x0:x0 + rw] = _clip(patch)
        covered += rh * rw
    return out


def dirt_contamination(img, severity, rng):
    """Brown / grey stains alpha-blended on the object (food residue, mud)."""
    h, w = img.shape[:2]
    mask = np.zeros((h, w), np.float32)
    n_blobs = 2 + 2 * severity
    for _ in range(n_blobs):
        centre = (int(rng.integers(0, w)), int(rng.integers(0, h)))
        axes = (int(rng.uniform(0.04, 0.12) * w * (1 + severity / 5)), int(rng.uniform(0.03, 0.10) * h * (1 + severity / 5)))
        cv2.ellipse(mask, centre, axes, float(rng.uniform(0, 180)), 0, 360, 1.0, -1)
    mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=2 * _scale(img) + 1)
    alpha = np.clip(mask * [0.35, 0.45, 0.55, 0.65, 0.75][severity - 1], 0, 1)[..., None]
    stain = np.array([int(rng.integers(60, 110)), int(rng.integers(45, 80)), int(rng.integers(25, 55))], np.float32)
    stain_img = stain + rng.normal(0, 12, img.shape)
    return _clip(img * (1 - alpha) + stain_img * alpha)


def deformation(img, severity, rng):
    """Perspective warp + smooth elastic displacement (crushed / bent items)."""
    h, w = img.shape[:2]
    d = [0.04, 0.07, 0.10, 0.13, 0.17][severity - 1]
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = src + rng.uniform(-d, d, (4, 2)).astype(np.float32) * np.float32([w, h])
    warped = cv2.warpPerspective(img, cv2.getPerspectiveTransform(src, dst), (w, h),
                                 borderMode=cv2.BORDER_REFLECT_101)
    amp = [2, 3, 4, 6, 8][severity - 1] * _scale(img)
    sigma = 8 * _scale(img)
    dx = cv2.GaussianBlur(rng.uniform(-1, 1, (h, w)).astype(np.float32), (0, 0), sigma)
    dy = cv2.GaussianBlur(rng.uniform(-1, 1, (h, w)).astype(np.float32), (0, 0), sigma)
    dx *= amp / (np.abs(dx).max() + 1e-6)
    dy *= amp / (np.abs(dy).max() + 1e-6)
    grid_x, grid_y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return cv2.remap(warped, grid_x + dx, grid_y + dy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)


def jpeg_compression(img, severity, rng):
    quality = [40, 25, 15, 10, 6][severity - 1]
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:  # pragma: no cover
        return img
    return cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


DEGRADATIONS: dict[str, Callable] = {
    "gaussian_blur": gaussian_blur,
    "motion_blur": motion_blur,
    "gaussian_noise": gaussian_noise,
    "low_illumination": low_illumination,
    "overexposure": overexposure,
    "partial_occlusion": partial_occlusion,
    "dirt_contamination": dirt_contamination,
    "deformation": deformation,
    "jpeg_compression": jpeg_compression,
}


def apply_degradation(img: np.ndarray, name: str, severity: int, rng: np.random.Generator) -> np.ndarray:
    if name not in DEGRADATIONS:
        raise KeyError(f"Unknown degradation {name!r}; choose from {sorted(DEGRADATIONS)}")
    if not 1 <= severity <= 5:
        raise ValueError("severity must be in 1..5")
    out = DEGRADATIONS[name](np.ascontiguousarray(img), severity, rng)
    assert out.shape == img.shape and out.dtype == np.uint8
    return out


class RandomDegrader:
    """Training-time degradation: 1..max_ops random operations, random severities."""

    def __init__(self, ops: list[str] | None = None, max_ops: int = 2, severity_range: tuple[int, int] = (1, 5)):
        self.ops = ops or list(DEGRADATIONS)
        self.max_ops = max_ops
        self.severity_range = severity_range

    def __call__(self, img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        n = int(rng.integers(1, self.max_ops + 1))
        for name in rng.choice(self.ops, size=n, replace=False):
            sev = int(rng.integers(self.severity_range[0], self.severity_range[1] + 1))
            img = apply_degradation(img, str(name), sev, rng)
        return img
