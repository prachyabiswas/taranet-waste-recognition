"""Fit temperature scaling, class prototypes, the unknown threshold and the
selective-prediction thresholds on the validation split (Steps 10, 12, 13).

    python scripts/calibrate.py --run-dir runs/taranet --data-dir work/data

Writes ``calibration.json`` (everything the app needs at inference time)
and ``calibration_report.json``.
"""

from __future__ import annotations

import argparse

import pandas as pd

from ..calibration import fit_calibrator
from ..config import apply_override, wrap
from ..utils import get_device, log, save_json
from .common import infer_df, load_checkpoint, read_manifest


def calibrate(run_dir: str, data_dir: str, device_pref: str = "auto", overrides: list[str] | None = None) -> dict:
    device = get_device(device_pref)
    model, label_space, ckpt = load_checkpoint(run_dir, device)
    cfg = ckpt["config"]
    for o in overrides or []:  # e.g. calibration.target_risk=0.01 to make ACCEPT stricter
        apply_override(cfg, o)
    cfg = wrap(cfg)
    ccfg = dict(cfg.get("calibration", {}))
    manifest = read_manifest(data_dir)
    val_df = manifest[manifest["usage"] == "val"]
    train_df = manifest[manifest["usage"] == "train"]
    cap = int(ccfg.get("max_proto_samples_per_class", 1000))
    proto_df = pd.concat([g.sample(min(len(g), cap), random_state=0) for _, g in train_df.groupby("coarse")],
                         ignore_index=True)

    log(f"calibrating on {len(val_df)} validation images; prototypes from {len(proto_df)} training images")
    val = infer_df(model, val_df, label_space, cfg, device)
    proto = infer_df(model, proto_df, label_space, cfg, device)
    cal, report = fit_calibrator(val["logits"], val["features"], val["target"], val["coarse"],
                                 proto["features"], proto["coarse"], label_space.matrix(), ccfg)
    out = cal.to_dict()
    out["label_space"] = label_space.to_dict()
    save_json(out, f"{run_dir}/calibration.json")
    save_json(report, f"{run_dir}/calibration_report.json")
    log(f"T={report['temperature']:.3f} | val NLL {report['val_nll_before']:.3f} -> {report['val_nll_after']:.3f} | "
        f"tau_accept={report['tau_accept']:.3f} tau_reject={report['tau_reject']:.3f}")
    return report


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--set", action="append", default=[], dest="overrides",
                    help="Override calibration settings, e.g. --set calibration.target_risk=0.01")
    args = ap.parse_args(argv)
    calibrate(args.run_dir, args.data_dir, args.device, args.overrides)


if __name__ == "__main__":
    main()
