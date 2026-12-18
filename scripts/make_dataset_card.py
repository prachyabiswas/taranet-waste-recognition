"""Build a Hub *dataset card* and a public manifest from the data preparation output. No images.

    python scripts/make_dataset_card.py --data-dir /kaggle/working/data --out build/dataset_card
    python scripts/make_dataset_card.py --data-dir DATA --out build/dataset_card --push prachya1/taranet-splits

The card lists how many images each source contributed to every split and role, the licence label each
source shows on its Kaggle page, and the manifest (relative source file name, labels, split, md5, size).
Local paths such as /kaggle/input/... are removed. Dataset images are never copied.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "deploy"))
from hub_common import DATASET_LICENSES, GITHUB, WEIGHTS_LICENSE_NOTE  # noqa: E402

PUBLIC_COLUMNS = ["dataset", "source_file", "source_label", "coarse", "fine", "usage", "split", "md5", "width", "height"]


def build_public_manifest(m: pd.DataFrame) -> pd.DataFrame:
    """Drop local paths: keep the file path relative to each source dataset's root folder."""
    m = m.copy()
    rel = pd.Series("", index=m.index, dtype=object)
    for name, g in m.groupby("dataset"):
        paths = g["orig_path"].fillna("").astype(str)
        real = paths[paths != ""]
        if real.empty:
            continue
        root = os.path.commonpath([os.path.dirname(p) for p in real]) if len(real) > 1 else os.path.dirname(real.iloc[0])
        # commonpath may land inside a class folder when every file shares one; step up to be safe
        rel.loc[g.index] = [os.path.relpath(p, root) if p else "" for p in paths]
    m["source_file"] = rel
    for c in PUBLIC_COLUMNS:
        if c not in m.columns:
            m[c] = ""
    return m[PUBLIC_COLUMNS]


def counts_table(m: pd.DataFrame) -> str:
    t = m.pivot_table(index="dataset", columns="usage", values="md5", aggfunc="count", fill_value=0)
    t["total"] = t.sum(axis=1)
    t.loc["total"] = t.sum()
    t = t.reset_index()
    cols = list(t.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in t.itertuples(index=False)]
    return "\n".join(lines)


def licence_table(datasets) -> str:
    rows = ["| Source | Where | Licence label shown there | Note |", "|---|---|---|---|"]
    for d in sorted(datasets):
        src, lic, note = DATASET_LICENSES.get(d, ("see manifest", "not recorded", ""))
        rows.append(f"| {d} | {src} | {lic} | {note} |")
    return "\n".join(rows)


def render_card(m: pd.DataFrame) -> str:
    usage = m["usage"].value_counts().to_dict()
    return f"""---
license: other
license_name: mixed-per-source
pretty_name: TaraNet splits and sources
tags:
  - waste-classification
  - manifest
---

# TaraNet data splits and sources

This repository holds **no images**. It records which public images TaraNet used, how they were split, and
under what licence each source was published, so the experiments can be reproduced from the original
datasets. Code: {GITHUB}

## What `manifest.csv` contains

One row per kept image: `dataset`, `source_file` (path inside the source dataset), `source_label`
(the source's own class name), `coarse` and `fine` (TaraNet taxonomy labels), `usage`, `split`, `md5`, `width`, `height`.

`usage` values: train, val, test (known waste classes); oe (outlier-exposure images, only from the training sources);
unknown_test (held-out unfamiliar items); external and external_unknown (datasets never trained on).
Splits are grouped so near-identical photos stay on one side (md5 and perceptual-hash deduplication).

Images per source and usage ({len(m)} in total; {', '.join(f'{k}: {v}' for k, v in sorted(usage.items()))}):

{counts_table(m)}

## Licences of the sources

{licence_table(m['dataset'].unique())}

The labels above are what each uploader declared on its Kaggle page, copied when the project was built.
They are not a legal opinion; check the source before reuse. To get the images, download each source dataset
yourself and run `scripts/prepare_data.py` from the code repository.

## Consequence for trained weights

{WEIGHTS_LICENSE_NOTE}
"""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", required=True, help="folder holding manifest.csv from prepare_data.py")
    ap.add_argument("--out", required=True)
    ap.add_argument("--push", default=None, help="Hub dataset repo id, e.g. prachya1/taranet-splits")
    args = ap.parse_args()

    m = pd.read_csv(Path(args.data_dir) / "manifest.csv")
    pub = build_public_manifest(m)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    pub.to_csv(out / "manifest.csv", index=False)
    (out / "README.md").write_text(render_card(pub), encoding="utf-8")
    leaked = pub["source_file"].astype(str).str.contains("/kaggle/|^/", regex=True).sum()
    print(f"wrote {out}/README.md and manifest.csv ({len(pub)} rows); absolute paths left: {leaked}")
    if leaked:
        sys.exit("absolute paths remain in source_file; refusing")
    if args.push:
        from huggingface_hub import HfApi
        api = HfApi()
        api.create_repo(args.push, repo_type="dataset", exist_ok=True)
        api.upload_folder(folder_path=str(out), repo_id=args.push, repo_type="dataset",
                          commit_message="Add split manifest and licence table (no images)")
        print(f"done: https://huggingface.co/datasets/{args.push}")


if __name__ == "__main__":
    main()
