import numpy as np
import pandas as pd
import pytest
from PIL import Image

from taranet.data.dedup import UnionFind, near_duplicate_pairs, thumbnail_vector
from taranet.data.degradations import DEGRADATIONS, RandomDegrader, apply_degradation
from taranet.data.splits import group_split


def _img(size=64, seed=0):
    rng = np.random.default_rng(seed)
    base = np.zeros((size, size, 3), np.uint8)
    base[size // 4: 3 * size // 4, size // 3: 2 * size // 3] = rng.integers(60, 250, 3)
    return np.clip(base + rng.normal(0, 10, base.shape), 0, 255).astype(np.uint8)


@pytest.mark.parametrize("name", sorted(DEGRADATIONS))
@pytest.mark.parametrize("size", [64, 224])
def test_degradations_shape_dtype_determinism(name, size):
    img = _img(size)
    a = apply_degradation(img, name, 3, np.random.default_rng(1))
    b = apply_degradation(img, name, 3, np.random.default_rng(1))
    assert a.shape == img.shape and a.dtype == np.uint8
    assert np.array_equal(a, b), "same seed must give the same degraded image"
    assert not np.array_equal(a, img), "a degradation must change the image"


def test_blur_severity_is_monotonic():
    img = _img(128)
    sharpness = [np.abs(np.diff(apply_degradation(img, "gaussian_blur", s, np.random.default_rng(0)).astype(float),
                                axis=1)).mean() for s in range(1, 6)]
    assert all(x > y for x, y in zip(sharpness, sharpness[1:]))


def test_random_degrader():
    out = RandomDegrader(max_ops=2)(_img(), np.random.default_rng(3))
    assert out.shape == (64, 64, 3)


def test_near_duplicates_found_and_lookalikes_rejected():
    rng = np.random.default_rng(0)
    scenes = [Image.fromarray(rng.integers(0, 255, (16, 16, 3), dtype=np.uint8).repeat(8, 0).repeat(8, 1))
              for _ in range(3)]
    resized = scenes[0].resize((64, 64))   # a resized copy of scene 0
    thumbs = np.stack([thumbnail_vector(im) for im in [*scenes, resized]])
    pairs = near_duplicate_pairs(thumbs)
    assert (0, 3) in pairs
    assert not any(p in pairs for p in [(0, 1), (0, 2), (1, 2)])


def test_union_find():
    uf = UnionFind(5)
    uf.union(0, 1)
    uf.union(3, 4)
    uf.union(1, 4)
    g = uf.groups()
    assert g[0] == g[1] == g[3] == g[4] != g[2]


def test_group_split_keeps_groups_together_and_respects_ratios():
    rng = np.random.default_rng(0)
    rows = []
    for g in range(300):
        for _ in range(int(rng.integers(1, 4))):
            rows.append({"group": f"g{g}", "dataset": "d", "strat_label": ["a", "b"][g % 2]})
    df = pd.DataFrame(rows)
    split = group_split(df, {"train": 0.7, "val": 0.1, "test": 0.2}, seed=1)
    assert (df.assign(s=split).groupby("group")["s"].nunique() == 1).all()
    share = split.value_counts(normalize=True)
    assert abs(share["train"] - 0.7) < 0.03 and abs(share["test"] - 0.2) < 0.03
