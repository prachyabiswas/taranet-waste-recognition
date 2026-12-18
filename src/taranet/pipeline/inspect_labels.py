"""Show how every raw label in the configured datasets maps to the unified
taxonomy, *before* any training. Exits with status 1 if a label is unmapped.

Run this first on a new download; fix surprises with ``taxonomy_overrides``
in the data config, e.g.::

    taxonomy_overrides:
      waste_segregation:
        "Biodegradable": organic/biodegradable
        "Some Odd Folder": ignore
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter

import pandas as pd

from ..config import add_config_args, load_config
from ..data.sources import discover_folder_dataset
from ..data.taco import find_annotations
from ..data.taxonomy import UNMAPPED, map_label


def label_counts(cfg) -> list[dict]:
    rows = []
    for name, spec in cfg["datasets"].items():
        if spec.get("format", "folder") == "taco":
            with open(find_annotations(spec["root"]), "r", encoding="utf-8") as fh:
                coco = json.load(fh)
            cats = {c["id"]: c["name"] for c in coco["categories"]}
            counts = Counter(cats[a["category_id"]] for a in coco["annotations"])
            unit = "boxes"
        else:
            recs, _ = discover_folder_dataset(spec["root"], name)
            counts = Counter(r["source_label"] for r in recs)
            unit = "images"
        for label, n in sorted(counts.items()):
            m = map_label(name, label, cfg.get("taxonomy_overrides") or {})
            rows.append({"dataset": name, "role": spec.get("role", "train"), "raw_label": label, unit: n,
                         "coarse": m.coarse, "fine": m.fine, "rule": m.rule})
    return rows


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(ap)
    args = ap.parse_args(argv)
    cfg = load_config(args.config, args.overrides)
    df = pd.DataFrame(label_counts(cfg)).fillna("")
    with pd.option_context("display.max_rows", 500, "display.width", 200):
        print(df.to_string(index=False))
    bad = df[df["coarse"] == UNMAPPED]
    if len(bad):
        print(f"\n{len(bad)} unmapped label(s). Add them to taxonomy_overrides in your data config.")
        sys.exit(1)
    print("\nAll labels mapped.")


if __name__ == "__main__":
    main()
