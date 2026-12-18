"""Image verification, exact / near-duplicate detection (proposal Step 2).

Why this matters here: public waste datasets are frequently re-uploaded
and re-mixed. The same TrashNet photo can appear in a "dataset-resized"
and a "dataset-original" folder, or inside another dataset entirely. If a
copy of a training image sits in the test set or in an *external*
validation set, the reported generalisation is inflated.

* **Exact duplicates**: MD5 of the file bytes.
* **Near duplicates** (resized, recompressed, re-uploaded copies): every
  image is reduced to a 32x32 grayscale thumbnail. Two images are near
  duplicates when their thumbnails have Pearson correlation >= 0.97 *and*
  mean absolute difference <= 8 grey levels. All N^2 pairs are compared
  exactly, as chunked matrix products of z-normalised thumbnails (about
  N^2 x 1024 multiply-adds: seconds for tens of thousands of images).

  Hashes such as dHash were tried first and rejected: on product-style
  photos with flat white backgrounds (TrashNet) most hash bits come from
  background noise, so a resized copy can differ by many bits.
"""

from __future__ import annotations

import hashlib
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

Image.MAX_IMAGE_PIXELS = 200_000_000


def file_md5(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def dhash(img: Image.Image, size: int = 8) -> int:
    small = np.asarray(img.convert("L").resize((size + 1, size), Image.BILINEAR), dtype=np.int16)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    value = 0
    for b in bits:
        value = (value << 1) | int(b)
    return value


def thumbnail_vector(img: Image.Image, size: int = 32) -> np.ndarray:
    return np.asarray(img.convert("L").resize((size, size), Image.BILINEAR), dtype=np.uint8).flatten()


def load_rgb(path: str | Path) -> Image.Image:
    img = Image.open(path)
    img = ImageOps.exif_transpose(img)
    return img.convert("RGB")


def process_image(job: tuple) -> dict:
    """Verify, hash and optionally cache a resized copy of one image (runs in a worker)."""
    idx, path, min_side, cache_path, cache_short_side = job
    out = {"idx": idx, "ok": False, "reason": "", "width": 0, "height": 0, "md5": "", "dhash": 0,
           "cached_path": "", "thumb": np.zeros(1024, np.uint8)}
    try:
        out["md5"] = file_md5(path)
        with Image.open(path) as probe:
            probe.verify()
        img = load_rgb(path)
    except Exception as exc:  # truncated / corrupted / not an image
        out["reason"] = f"unreadable: {type(exc).__name__}"
        return out
    w, h = img.size
    out["width"], out["height"] = w, h
    if min(w, h) < min_side:
        out["reason"] = f"too_small (<{min_side}px)"
        return out
    out["dhash"] = dhash(img)
    out["thumb"] = thumbnail_vector(img)
    if cache_path:
        short = min(w, h)
        if short > cache_short_side:
            scale = cache_short_side / short
            img = img.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.BICUBIC)
        Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
        img.save(cache_path, quality=92)
        out["cached_path"] = str(cache_path)
    out["ok"] = True
    return out


def process_all(jobs: list[tuple], workers: int = 4) -> list[dict]:
    if workers <= 1:
        return [process_image(j) for j in jobs]
    with Pool(workers) as pool:
        return list(pool.imap(process_image, jobs, chunksize=32))


# ------------------------------------------------------------ near duplicates
def near_duplicate_pairs(thumbs: np.ndarray, min_corr: float = 0.97, max_mean_abs_diff: float = 8.0,
                         min_std: float = 1.5, chunk: int = 512) -> set[tuple[int, int]]:
    """All index pairs (i < j) whose thumbnails match. Near-flat thumbnails
    (std < min_std grey levels) carry no structure and are left to MD5."""
    t = thumbs.astype(np.float32)
    n, d = t.shape
    sd = t.std(axis=1)
    informative = np.where(sd >= min_std)[0]
    z = (t[informative] - t[informative].mean(axis=1, keepdims=True)) / sd[informative, None]
    pairs: set[tuple[int, int]] = set()
    for start in range(0, len(informative), chunk):
        block = z[start:start + chunk] @ z.T / d
        rows, cols = np.nonzero(block >= min_corr)
        keep = cols > rows + start                      # each unordered pair once, no self-pairs
        a, b = informative[rows[keep] + start], informative[cols[keep]]
        for s0 in range(0, len(a), 100_000):            # brightness check, vectorised in batches
            ia, ib = a[s0:s0 + 100_000], b[s0:s0 + 100_000]
            ok = np.abs(t[ia] - t[ib]).mean(axis=1) <= max_mean_abs_diff
            pairs.update(zip(ia[ok].tolist(), ib[ok].tolist()))
    return pairs


class UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)

    def groups(self) -> list[int]:
        return [self.find(i) for i in range(len(self.parent))]
