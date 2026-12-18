"""Package a trained, calibrated, evaluated run for deployment.

    python scripts/export_artifacts.py --run-dir runs/taranet --data-dir work/data --out app/artifacts

Writes into ``--out``:
    model.pt          weights (fp16) + architecture config + label space
    calibration.json  temperature, prototypes, unknown + accept/reject thresholds
    model_card.json   headline metrics and data summary shown in the app
and copies demo images into ``app/examples`` (one confidently accepted
image per class from the test split, plus out-of-taxonomy examples),
chosen by running the exported predictor itself.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import pandas as pd
import torch

from ..data.dataset import load_image
from ..data.taxonomy import UNKNOWN
from ..inference import TaraNetPredictor
from ..utils import ensure_dir, load_json, log, save_json
from .common import read_manifest


def model_card(run_dir: Path, data_dir: Path) -> dict:
    res = load_json(run_dir / "results.json")
    card = {
        "run": run_dir.name,
        "internal_accuracy": res["internal"]["accuracy"],
        "internal_macro_f1": res["internal"]["macro_f1"],
        "external": {k: v["accuracy"] for k, v in res.get("external", {}).items()},
        "robustness_mean_accuracy": res.get("robustness_mean_accuracy"),
        "open_set_auroc": res.get("open_set", {}).get("scores", {}).get("combined", {}).get("auroc"),
        "unknown_rejection_rate": res.get("open_set", {}).get("unknown_rejection_rate"),
        "ece_before": res["calibration"]["internal_before"]["ece"],
        "ece_after": res["calibration"]["internal_after"]["ece"],
        "policy_internal": res["selective"]["policy_internal"],
        "policy_unknown": res["selective"].get("policy_unknown"),
    }
    rep = data_dir / "data_report.json"
    if rep.exists():
        card["data_counts"] = load_json(rep)["counts"]["by_usage"]
    return card


def pick_examples(pred: TaraNetPredictor, manifest: pd.DataFrame, out_dir: Path, per_class: int = 1,
                  n_unknown: int = 3, max_tries: int = 40) -> list[str]:
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    chosen = []
    test = manifest[manifest["usage"] == "test"].sample(frac=1.0, random_state=0)
    for cls, g in test.groupby("coarse"):
        found = 0
        for r in g.head(max_tries).itertuples():
            res = pred.predict(load_image(r.path))
            if res["decision"] == "accept" and res["label"] == cls:
                dst = out_dir / f"{cls}_{r.dataset}_{found}.jpg"
                load_image(r.path).save(dst, quality=92)
                chosen.append(str(dst))
                found += 1
                if found >= per_class:
                    break
    unk = manifest[manifest["usage"].isin(["unknown_test", "external_unknown"]) & (manifest["coarse"] == UNKNOWN)]
    unk = unk.sample(frac=1.0, random_state=0)
    seen_family = set()
    for r in unk.itertuples():
        if r.fine in seen_family:
            continue
        res = pred.predict(load_image(r.path))
        if res["decision"] == "reject":
            dst = out_dir / f"unknown_{r.fine}_{r.dataset}.jpg"
            load_image(r.path).save(dst, quality=92)
            chosen.append(str(dst))
            seen_family.add(r.fine)
        if len(seen_family) >= n_unknown:
            break
    return chosen


def export(run_dir: str, data_dir: str, out: str, examples_dir: str | None = None, half: bool = True) -> Path:
    run_dir, data_dir, out = Path(run_dir), Path(data_dir), ensure_dir(out)
    ckpt = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=False)
    state = {k: (v.half() if half and v.is_floating_point() else v) for k, v in ckpt["model_state"].items()}
    torch.save({"model_state": state, "model_cfg": ckpt["model_cfg"], "label_space": ckpt["label_space"],
                "domains": ckpt["domains"], "img_size": ckpt["img_size"], "epoch": ckpt["epoch"]}, out / "model.pt")
    shutil.copy(run_dir / "calibration.json", out / "calibration.json")
    save_json(model_card(run_dir, data_dir), out / "model_card.json")
    size_mb = (out / "model.pt").stat().st_size / 1e6
    log(f"exported model ({size_mb:.1f} MB) and calibration to {out}")
    if examples_dir:
        pred = TaraNetPredictor.from_dir(out)
        chosen = pick_examples(pred, read_manifest(data_dir), Path(examples_dir))
        log(f"copied {len(chosen)} example images to {examples_dir}")
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out", default="app/artifacts")
    ap.add_argument("--examples-dir", default="app/examples")
    ap.add_argument("--fp32", action="store_true", help="Keep fp32 weights (default stores fp16, half the size)")
    args = ap.parse_args(argv)
    export(args.run_dir, args.data_dir, args.out, args.examples_dir, half=not args.fp32)


if __name__ == "__main__":
    main()
