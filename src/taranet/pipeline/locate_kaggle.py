"""Find the five datasets under /kaggle/input and write a resolved data config.

Kaggle mounts each attached dataset under ``/kaggle/input/<slug>/...`` and
the inner layout differs per upload. Datasets are recognised by content,
not by name:

* TACO                    a folder containing ``annotations.json``
* RealWaste               class folders "Food Organics", "Textile Trash", "Vegetation"
* Garbage Classification  class folders "battery", "shoes", "clothes"
* TrashNet                class folders cardboard/glass/metal/paper/plastic/trash
                          (only one copy if both "resized" and "original" exist)
* Waste Segregation       the remaining dataset whose path mentions "segregation"
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import yaml

from ..data.sources import is_image
from ..data.taxonomy import normalize


def scan(root: Path, max_depth: int = 8) -> dict[Path, dict]:
    info: dict[Path, dict] = {}
    base_depth = len(root.parts)
    for dirpath, dirnames, filenames in os.walk(root):
        p = Path(dirpath)
        if len(p.parts) - base_depth >= max_depth:
            dirnames[:] = []
        info[p] = {"children": {normalize(d) for d in dirnames},
                   "has_annotations": "annotations.json" in filenames,
                   "n_images": sum(1 for f in filenames if is_image(f))}
    return info


def subtree_images(info: dict, d: Path) -> int:
    return sum(v["n_images"] for p, v in info.items() if p == d or d in p.parents)


def locate(input_root: str = "/kaggle/input") -> dict[str, str]:
    root = Path(input_root)
    info = scan(root)
    found: dict[str, str] = {}

    ann = sorted((p for p, v in info.items() if v["has_annotations"]), key=lambda p: (p.name != "data", len(p.parts)))
    if ann:
        found["taco"] = str(ann[0].parent if ann[0].name == "data" else ann[0])

    def with_children(required: set[str], forbidden: set[str] = frozenset()) -> list[Path]:
        return [p for p, v in info.items() if required <= v["children"] and not (forbidden & v["children"])]

    rw = with_children({"food_organics", "textile_trash", "vegetation"})
    if rw:
        found["realwaste"] = str(rw[0])
    gc = with_children({"battery", "shoes", "clothes"})
    if gc:
        found["garbage_classification"] = str(max(gc, key=lambda p: subtree_images(info, p)))
    tn = with_children({"cardboard", "glass", "metal", "paper", "plastic", "trash"}, {"battery", "shoes", "clothes"})
    if tn:
        resized = [p for p in tn if "resized" in str(p).lower()]
        found["trashnet"] = str(resized[0] if resized else max(tn, key=lambda p: subtree_images(info, p)))

    used = [Path(v) for v in found.values()]
    seg = [p for p in info if "segregation" in str(p).lower() and len(p.parts) == len(root.parts) + 1]
    seg = seg or sorted((p for p in info if "segregation" in str(p).lower()), key=lambda p: len(p.parts))
    seg = [p for p in seg if not any(u == p or u in p.parents or p in u.parents for u in used)]
    if seg:
        found["waste_segregation"] = str(seg[0])
    return found


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input-root", default="/kaggle/input")
    ap.add_argument("--template", default="configs/data_kaggle.yaml")
    ap.add_argument("--out", default="configs/data_kaggle_resolved.yaml")
    args = ap.parse_args(argv)
    found = locate(args.input_root)
    with open(args.template, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    missing = []
    for name in cfg["datasets"]:
        if name in found:
            cfg["datasets"][name]["root"] = found[name]
            print(f"  {name:24s} -> {found[name]}")
        else:
            missing.append(name)
            print(f"  {name:24s} -> NOT FOUND")
    with open(args.out, "w", encoding="utf-8") as fh:
        yaml.safe_dump(cfg, fh, sort_keys=False)
    print(f"wrote {args.out}")
    if missing:
        raise SystemExit(f"Missing datasets {missing}: attach them with 'Add Input' or edit {args.out} by hand.")


if __name__ == "__main__":
    main()
