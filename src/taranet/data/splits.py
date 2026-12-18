"""Group-aware, stratified train / val / test split (proposal Step 2).

All images in one group (near-duplicates, or crops of the same TACO photo)
go to the same split. Within each stratum (dataset x class) groups are
shuffled and assigned greedily to whichever split is furthest below its
target share, which keeps class proportions close to 70 / 10 / 20 even when
groups have different sizes.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def group_split(df: pd.DataFrame, ratios: dict[str, float], seed: int = 42,
                group_col: str = "group", strata_cols: tuple[str, ...] = ("dataset", "strat_label")) -> pd.Series:
    names = list(ratios)
    weights = np.array([ratios[n] for n in names], dtype=float)
    weights = weights / weights.sum()
    rng = np.random.default_rng(seed)

    # One stratum per group: the most common stratum among its members.
    strata = df[list(strata_cols)].astype(str).agg("|".join, axis=1)
    group_stratum = strata.groupby(df[group_col]).agg(lambda s: s.value_counts().index[0])
    group_size = df.groupby(group_col).size()

    assignment: dict = {}
    for stratum, groups in group_stratum.groupby(group_stratum):
        gids = list(groups.index)
        rng.shuffle(gids)
        # Largest groups first so the greedy fill stays balanced.
        gids.sort(key=lambda g: -group_size[g])
        total = group_size[gids].sum()
        filled = np.zeros(len(names))
        for g in gids:
            deficit = weights * total - filled
            k = int(np.argmax(deficit))
            assignment[g] = names[k]
            filled[k] += group_size[g]
    return df[group_col].map(assignment)
