"""Steps 1-3: collect all datasets, map labels to the unified taxonomy,
verify images, remove duplicates and cross-dataset leakage, and split.

Output (in ``--out``):
    manifest.csv      one row per usable image with its role in the study
    data_report.json  every count and every dropped image, with the reason
    data_report.md    the same, readable
    images/           resized cached copies (optional, speeds up training)
    taco_crops/       object crops extracted from TACO photos

Usage values in the manifest:
    train / val / test    known classes from the training sources (70/10/20)
    oe                    out-of-taxonomy images from the training sources,
                          used only for unknown-waste simulation (Step 11)
    unknown_test          out-of-taxonomy images from the training sources
                          kept for open-set testing (Step 16)
    external              known classes from external datasets (Step 14)
    external_unknown      out-of-taxonomy images from external datasets
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import add_config_args, load_config, save_config
from ..data.dedup import UnionFind, near_duplicate_pairs, process_all
from ..data.sources import discover_folder_dataset
from ..data.splits import group_split
from ..data.taco import crop_taco
from ..data.taxonomy import IGNORE, KNOWN_CLASSES, UNKNOWN, UNMAPPED, map_label, normalize
from ..utils import ensure_dir, log, save_json


def collect(cfg, out_dir: Path) -> tuple[pd.DataFrame, dict]:
    rows, stats = [], {}
    for name, spec in cfg["datasets"].items():
        role = spec.get("role", "train")
        if role not in ("train", "external"):
            raise ValueError(f"datasets.{name}.role must be 'train' or 'external'")
        fmt = spec.get("format", "folder")
        log(f"collecting {name} ({fmt}, role={role}) from {spec['root']}")
        if fmt == "taco":
            tc = cfg.get("taco", {})
            recs, st = crop_taco(spec["root"], out_dir / "taco_crops", context_pad=tc.get("context_pad", 0.15),
                                 min_box_side=tc.get("min_box_side", 40), max_side=tc.get("max_side", 512))
        else:
            recs, st = discover_folder_dataset(spec["root"], name)
        for r in recs:
            r.update(dataset=name, role=role)
        rows.extend(recs)
        stats[name] = st
        log(f"  {name}: {len(recs)} images")
    df = pd.DataFrame(rows)
    for col in ("group_key", "orig_path"):
        if col not in df:
            df[col] = ""
    df["group_key"] = df["group_key"].fillna("")
    df["orig_path"] = df["orig_path"].fillna("")
    df.loc[df["orig_path"] == "", "orig_path"] = df["path"]
    return df, stats


def apply_taxonomy(df: pd.DataFrame, overrides: dict | None) -> pd.DataFrame:
    cache = {}
    coarse, fine, rule = [], [], []
    for ds, lbl in zip(df["dataset"], df["source_label"]):
        key = (ds, lbl)
        if key not in cache:
            cache[key] = map_label(ds, lbl, overrides)
        m = cache[key]
        coarse.append(m.coarse)
        fine.append(m.fine)
        rule.append(m.rule)
    df = df.copy()
    df["source_label_norm"] = [normalize(x) for x in df["source_label"]]
    df["coarse"], df["fine"], df["rule"] = coarse, fine, rule
    return df


def mapping_table(df: pd.DataFrame) -> list[dict]:
    g = df.groupby(["dataset", "source_label", "coarse", "fine", "rule"]).size().reset_index(name="count")
    return g.sort_values(["dataset", "source_label"]).to_dict("records")


def prepare(cfg, out_dir: str | Path, workers: int = 4) -> tuple[pd.DataFrame, dict]:
    out_dir = ensure_dir(out_dir)
    report: dict = {"dropped": defaultdict(Counter)}
    df, report["collection"] = collect(cfg, out_dir)
    df = apply_taxonomy(df, cfg.get("taxonomy_overrides") or {})
    report["mapping"] = mapping_table(df)

    unmapped = df[df["coarse"] == UNMAPPED]
    if len(unmapped):
        labels = sorted(set(zip(unmapped["dataset"], unmapped["source_label"])))
        log(f"WARNING: {len(unmapped)} images have unmapped labels: {labels[:20]}")
        if cfg.get("strict_taxonomy", True):
            raise SystemExit("Unmapped labels found. Add them to taxonomy_overrides in the data config "
                             "(see scripts/inspect_labels.py), or set strict_taxonomy: false to drop them.")
    for ds, n in df[df["coarse"].isin([UNMAPPED, IGNORE])].groupby("dataset").size().items():
        report["dropped"][ds]["ignored_or_unmapped_label"] += int(n)
    df = df[~df["coarse"].isin([UNMAPPED, IGNORE])].reset_index(drop=True)

    # ---- verify, hash, cache (Step 2)
    dcfg = cfg.get("dedup", {})
    cache_side = cfg.get("cache_short_side")
    jobs = []
    for i, r in enumerate(df.itertuples()):
        cache_path = str(out_dir / "images" / r.dataset / f"{i:07d}.jpg") if cache_side else ""
        jobs.append((i, r.path, int(dcfg.get("min_side", 32)), cache_path, int(cache_side or 0)))
    log(f"verifying + hashing {len(jobs)} images with {workers} workers")
    res = pd.DataFrame(process_all(jobs, workers)).set_index("idx").sort_index()
    df = pd.concat([df, res[["ok", "reason", "width", "height", "md5", "dhash", "cached_path"]]], axis=1)
    thumbs_all = np.stack(res["thumb"].to_list())
    for (ds, reason), n in df[~df["ok"]].groupby(["dataset", "reason"]).size().items():
        report["dropped"][ds][f"invalid: {reason}"] += int(n)
    ok_mask = df["ok"].to_numpy()
    thumbs = thumbs_all[ok_mask]
    df = df[ok_mask].reset_index(drop=True)
    if cache_side:
        df["path"] = df["cached_path"]

    # ---- duplicates and leakage
    n = len(df)
    dup = UnionFind(n)
    first_by_md5: dict[str, int] = {}
    for i, h in enumerate(df["md5"]):
        if h in first_by_md5:
            dup.union(first_by_md5[h], i)
        else:
            first_by_md5[h] = i
    log("searching near-duplicates (all pairs, thumbnail correlation)")
    pairs = near_duplicate_pairs(thumbs, float(dcfg.get("min_corr", 0.97)), float(dcfg.get("max_mean_abs_diff", 8.0)))
    for i, j in pairs:
        dup.union(i, j)
    df["dup_group"] = dup.groups()
    report["near_duplicate_pairs"] = len(pairs)

    drop = np.zeros(n, dtype=bool)
    reasons = [""] * n
    for _, members in df.groupby("dup_group").groups.items():
        members = list(members)
        if len(members) == 1:
            continue
        sub = df.loc[members]
        train_m = sub[sub["role"] == "train"]
        ext_m = sub[sub["role"] == "external"]
        if len(train_m) and len(ext_m):
            for i in ext_m.index:
                drop[i], reasons[i] = True, "leak: duplicate of a training-source image"
            ext_m = ext_m.iloc[0:0]
        for part in (train_m, ext_m):
            if not len(part):
                continue
            if part["coarse"].nunique() > 1 or (part["coarse"] == UNKNOWN).any() and part["fine"].nunique() > 1:
                for i in part.index:
                    drop[i], reasons[i] = True, "conflict: duplicate images with different labels"
                continue
            seen = set()
            for i in part.index:
                if df.at[i, "md5"] in seen:
                    drop[i], reasons[i] = True, "exact duplicate"
                seen.add(df.at[i, "md5"])
    df["drop_reason"] = reasons
    for (ds, reason), cnt in df[drop].groupby(["dataset", "drop_reason"]).size().items():
        report["dropped"][ds][reason] += int(cnt)
    df = df[~drop].reset_index(drop=True)

    # ---- split groups: near-duplicates + crops of the same photo stay together
    split_uf = UnionFind(len(df))
    first_by_key: dict[str, int] = {}
    for i, (g, key) in enumerate(zip(df["dup_group"], df["group_key"])):
        for k in (f"dup:{g}", f"key:{key}" if key else None):
            if k is None:
                continue
            if k in first_by_key:
                split_uf.union(first_by_key[k], i)
            else:
                first_by_key[k] = i
    df["group"] = [f"g{x}" for x in split_uf.groups()]
    sizes = df["group"].value_counts()
    report["largest_split_group"] = int(sizes.iloc[0]) if len(sizes) else 0
    if len(sizes) and sizes.iloc[0] > 0.02 * len(df):
        log(f"WARNING: one split group holds {sizes.iloc[0]} images ({sizes.iloc[0] / len(df):.1%}). "
            "Duplicate matching may be too loose for this data; consider a higher dedup.min_corr.")

    # ---- splits (Step 2) and usage
    sp = cfg.get("split", {})
    ratios = {"train": sp.get("train", 0.7), "val": sp.get("val", 0.1), "test": sp.get("test", 0.2)}
    df["strat_label"] = np.where(df["coarse"] == UNKNOWN, "unknown:" + df["fine"], df["coarse"])
    df["split"] = ""
    tr = df["role"] == "train"
    df.loc[tr, "split"] = group_split(df[tr], ratios, seed=sp.get("seed", 42)).values
    df.loc[~tr, "split"] = "external"

    exclude = set(cfg.get("open_set", {}).get("oe_exclude_families", []) or [])
    use_oe = cfg.get("open_set", {}).get("use_reserved_unknowns", True)
    usage = []
    for r in df.itertuples():
        if r.role == "external":
            usage.append("external_unknown" if r.coarse == UNKNOWN else "external")
        elif r.coarse == UNKNOWN:
            usage.append("oe" if (use_oe and r.split == "train" and r.fine not in exclude) else "unknown_test")
        else:
            usage.append(r.split)
    df["usage"] = usage
    df["domain"] = df["dataset"]
    oe_families = set(df.loc[df["usage"] == "oe", "fine"])
    df["unknown_family_seen_in_oe"] = np.where(df["coarse"] == UNKNOWN, df["fine"].isin(oe_families), False)

    cols = ["path", "orig_path", "dataset", "role", "domain", "source_label", "source_label_norm", "coarse", "fine",
            "rule", "usage", "split", "group", "md5", "dhash", "width", "height", "unknown_family_seen_in_oe"]
    df = df[cols]
    df["dhash"] = df["dhash"].astype(str)
    df.to_csv(out_dir / "manifest.csv", index=False)

    report["dropped"] = {k: dict(v) for k, v in report["dropped"].items()}
    report["counts"] = {
        "by_usage": df.groupby("usage").size().to_dict(),
        "by_dataset_usage": {f"{a}|{b}": int(c) for (a, b), c in df.groupby(["dataset", "usage"]).size().items()},
        "by_usage_class": {f"{a}|{b}": int(c) for (a, b), c in df.groupby(["usage", "coarse"]).size().items()},
        "unknown_by_usage_family": {f"{a}|{b}": int(c) for (a, b), c in
                                    df[df["coarse"] == UNKNOWN].groupby(["usage", "fine"]).size().items()},
    }
    report["oe_families"] = sorted(oe_families)
    report["oe_excluded_families"] = sorted(exclude)
    report["known_classes"] = list(KNOWN_CLASSES)
    save_json(report, out_dir / "data_report.json")
    (out_dir / "data_report.md").write_text(report_markdown(df, report), encoding="utf-8")
    log(f"manifest: {len(df)} images -> {out_dir / 'manifest.csv'}")
    return df, report


def report_markdown(df: pd.DataFrame, report: dict) -> str:
    lines = ["# Data preparation report", ""]
    lines += ["## Images per dataset and usage", ""]
    tab = df.pivot_table(index="dataset", columns="usage", values="path", aggfunc="count", fill_value=0)
    lines += [_md_table(tab.reset_index()), ""]
    lines += ["## Known-class distribution per usage", ""]
    known = df[df["coarse"].isin(KNOWN_CLASSES)]
    tab = known.pivot_table(index="usage", columns="coarse", values="path", aggfunc="count", fill_value=0)
    lines += [_md_table(tab.reset_index()), ""]
    unk = df[df["coarse"] == UNKNOWN]
    if len(unk):
        lines += ["## Out-of-taxonomy (open-set) images per family", ""]
        tab = unk.pivot_table(index="fine", columns="usage", values="path", aggfunc="count", fill_value=0)
        lines += [_md_table(tab.reset_index()), ""]
    lines += ["## Removed images", ""]
    rows = [{"dataset": ds, "reason": r, "count": c} for ds, d in report["dropped"].items() for r, c in d.items()]
    lines += [_md_table(pd.DataFrame(rows)) if rows else "None.", ""]
    lines += [f"Near-duplicate pairs found (32x32 thumbnail correlation): {report['near_duplicate_pairs']}", ""]
    lines += ["## Label mapping (raw label -> unified taxonomy)", ""]
    lines += [_md_table(pd.DataFrame(report["mapping"])), ""]
    return "\n".join(lines)


def _md_table(df: pd.DataFrame) -> str:
    if df is None or not len(df):
        return "(empty)"
    cols = [str(c) for c in df.columns]
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for row in df.itertuples(index=False):
        out.append("| " + " | ".join(str(v) for v in row) + " |")
    return "\n".join(out)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(ap)
    ap.add_argument("--out", required=True, help="Output directory for manifest and cached images")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args(argv)
    cfg = load_config(args.config, args.overrides)
    save_config(cfg, Path(args.out) / "data_config.yaml")
    prepare(cfg, args.out, args.workers)


if __name__ == "__main__":
    main()
