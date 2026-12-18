"""Run the comparison study: TaraNet, baselines and ablations (Sections 4.3-4.11).

Each experiment = train -> calibrate -> evaluate with identical data,
calibration and evaluation settings; only the model / loss settings differ.

    python scripts/run_experiments.py --suite core --data-dir work/data --runs-dir runs
    python scripts/run_experiments.py --suite ablations --set train.epochs=8 ...
    python scripts/run_experiments.py --only taranet baseline_resnet50 ...

Finished experiments (results.json present) are skipped, so an interrupted
Kaggle session can simply be re-run.
"""

from __future__ import annotations

import argparse
import time
import traceback
from pathlib import Path

from ..config import load_config
from ..utils import log
from .calibrate import calibrate
from .evaluate import evaluate
from .train import train

B = "configs/baseline.yaml"

# name -> (extra config files, overrides, description)
EXPERIMENTS: dict[str, tuple[list[str], list[str], str]] = {
    "taranet": ([], [], "Full TaraNet"),
    # ---- baselines (Table 4.2). Same data, sampler, epochs, calibration and evaluation.
    "baseline_convnext_tiny": ([B], ["model.backbone=convnext_tiny.fb_in22k_ft_in1k"], "ConvNeXt-Tiny (TaraNet's semantic backbone alone)"),
    "baseline_resnet50": ([B], ["model.backbone=resnet50.a1_in1k"], "ResNet50"),
    "baseline_efficientnet_b0": ([B], ["model.backbone=efficientnet_b0.ra_in1k"], "EfficientNet-B0"),
    "baseline_mobilenetv3_large": ([B], ["model.backbone=mobilenetv3_large_100.ra_in1k"], "MobileNetV3-Large"),
    "baseline_densenet121": ([B], ["model.backbone=densenet121.ra_in1k"], "DenseNet121"),
    "baseline_vit_small": ([B], ["model.backbone=vit_small_patch16_224.augreg_in21k_ft_in1k"], "ViT-Small/16"),
    "baseline_swin_tiny": ([B], ["model.backbone=swin_tiny_patch4_window7_224.ms_in1k"], "Swin-Tiny"),
    # ---- ablations (Table 4.6): remove one component at a time
    "ablation_no_taxonomy": ([], ["label_space=raw"], "without unified taxonomy mapping (dataset-specific labels)"),
    "ablation_no_domain_adaptation": ([], ["model.use_grl=false", "loss.w_dom=0.0"], "without GRL domain adaptation"),
    "ablation_no_degradation_aug": ([], ["train.use_degradation_aug=false", "loss.w_deg=0.0", "loss.w_cons=0.0"],
                                    "without degradation-aware augmentation (and therefore no consistency loss)"),
    "ablation_no_consistency": ([], ["loss.w_cons=0.0"], "without robust feature (consistency) learning"),
    "ablation_no_material_branch": ([], ["model.use_material=false"], "without material-aware branch"),
    "ablation_no_semantic_branch": ([], ["model.use_semantic=false"], "without semantic branch"),
    "ablation_concat_fusion": ([], ["model.fusion=concat"], "concatenation instead of cross-attention"),
    "ablation_no_texture_stem": ([], ["model.use_texture_stem=false"], "material branch without the directional filter bank"),
    "ablation_no_unknown_simulation": ([], ["train.use_oe=false", "loss.w_oe=0.0"], "without unknown-waste simulation"),
}

SUITES = {
    "core": ["taranet", "baseline_convnext_tiny", "baseline_resnet50", "baseline_efficientnet_b0"],
    "baselines": [k for k in EXPERIMENTS if k.startswith("baseline_")],
    "ablations": [k for k in EXPERIMENTS if k.startswith("ablation_")],
    "all": list(EXPERIMENTS),
}


def run(names: list[str], base_configs: list[str], data_dir: str, runs_dir: str, overrides: list[str],
        repo_root: Path, device: str = "auto", force: bool = False) -> dict:
    status = {}
    for name in names:
        extra, exp_over, desc = EXPERIMENTS[name]
        run_dir = Path(runs_dir) / name
        if (run_dir / "results.json").exists() and not force:
            log(f"[{name}] already finished, skipping")
            status[name] = "skipped"
            continue
        log(f"===== {name}: {desc} =====")
        t0 = time.time()
        try:
            paths = [base_configs[0], *[str(repo_root / e) for e in extra], *base_configs[1:]]
            cfg = load_config(paths, [*exp_over, *overrides])
            cfg["experiment"] = {"name": name, "description": desc}
            train(cfg, data_dir, run_dir, device)
            calibrate(str(run_dir), data_dir, device)
            evaluate(str(run_dir), data_dir, device)
            status[name] = f"ok ({(time.time() - t0) / 60:.1f} min)"
        except Exception:  # keep going: one failing baseline must not kill a 10-hour session
            traceback.print_exc()
            status[name] = "failed"
        log(f"[{name}] {status[name]}")
    return status


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--suite", choices=sorted(SUITES), default=None)
    ap.add_argument("--only", nargs="*", default=None, help=f"Experiment names: {', '.join(EXPERIMENTS)}")
    ap.add_argument("--config", action="append", default=None,
                    help="Base config(s); default configs/taranet.yaml. Extra files (e.g. smoke.yaml) are applied last.")
    ap.add_argument("--set", action="append", default=[], dest="overrides")
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--runs-dir", required=True)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)
    names = args.only or SUITES[args.suite or "core"]
    unknown = [n for n in names if n not in EXPERIMENTS]
    if unknown:
        raise SystemExit(f"Unknown experiments: {unknown}")
    repo_root = Path(__file__).resolve().parents[3]
    base = args.config or [str(repo_root / "configs/taranet.yaml")]
    status = run(names, base, args.data_dir, args.runs_dir, args.overrides, repo_root, args.device, args.force)
    for k, v in status.items():
        print(f"{k:35s} {v}")


if __name__ == "__main__":
    main()
