"""Publish the trained model to a Hugging Face Hub *model* repo, with an honest model card.

    export HF_TOKEN=...            # or: huggingface-cli login (never paste a token into a chat)
    python deploy/push_model_repo.py --repo-id prachya1/taranet --from-space prachya1/TaraNet
    python deploy/push_model_repo.py --repo-id prachya1/taranet --dry-run --build-dir build/model_repo

Where the files come from:
  --from-space   download web/model/* from the live static Space (the real trained model)
  default        use ./web/model (created by deploy/export_onnx.py)
Optional extras: --fp32 PATH (full-precision ONNX), --weights PATH (PyTorch model.pt, fp16).
The script refuses a model card whose run is a smoke test (mock data) unless --allow-smoke is given.
Numbers in the card are read from model_card.json, never typed here.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from hub_common import GITHUB, SPACE, WEIGHTS_LICENSE_LINK, WEIGHTS_LICENSE_NAME, WEIGHTS_LICENSE_NOTE  # noqa: E402


def pct(v, d: int = 1) -> str:
    return f"{100 * v:.{d}f}%" if isinstance(v, (int, float)) else "not measured"


def render_model_card(card: dict, cal: dict, has_fp32: bool, has_weights: bool) -> str:
    w = card.get("web_model", {})
    pi, pu = card.get("policy_internal", {}), card.get("policy_unknown", {})
    ext = card.get("external", {})
    ext_line = ", ".join(f"{k.replace('_', ' ')} {pct(v)}" for k, v in ext.items()) or "not measured"
    dc = card.get("data_counts", {})
    classes = ", ".join(cal.get("classes", []))
    files = [
        "| `model.onnx` | int8 (dynamic quantisation) ONNX graph, the one the demo runs in the browser "
        f"({w.get('size_mb_web', '?')} MB). Inputs: `image` 1x3x{cal.get('img_size')}x{cal.get('img_size')}; outputs: logits, features, gate. |",
        "| `calibration.json` | Temperature, open-set statistics (energy + prototype distance) and the accept/reject thresholds, re-fitted on the int8 outputs. |",
        "| `model_card.json` | Raw numbers behind this card, as produced by the evaluation. |",
    ]
    if has_fp32:
        files.append("| `model_fp32.onnx` | Full-precision ONNX graph. |")
    if has_weights:
        files.append("| `model.pt` | PyTorch weights (fp16) and config, for the code in the GitHub repository. |")
    return f"""---
library_name: onnx
pipeline_tag: image-classification
license: other
license_name: {WEIGHTS_LICENSE_NAME}
license_link: {WEIGHTS_LICENSE_LINK}
tags:
  - waste-classification
  - open-set-recognition
  - selective-prediction
  - calibration
  - onnx
---

# TaraNet

Six-class waste recognition ({classes}) that answers **accept**, **review** or **reject**
instead of always guessing. Live demo (runs in your browser, nothing is uploaded): {SPACE}
Code and training pipeline: {GITHUB}

## Model

Two branches look at the same image: a ConvNeXt-Tiny branch (shape and context) and a ResNet-18 branch
with a fixed Gabor filter bank (surface texture), joined by cross-attention. Training adds a domain
classifier with gradient reversal, a consistency loss between each image and a degraded copy, and an
outlier-exposure loss on non-waste items. After training, temperature scaling calibrates the
probabilities and an energy-plus-prototype-distance score flags unfamiliar items.

## Files

| File | What it is |
|---|---|
{chr(10).join(files)}

## Measured results (run `{card.get('run')}`)

| Metric | Value |
|---|---|
| Accuracy, internal test set | {pct(card.get('internal_accuracy'), 2)} |
| Macro-F1, internal test set | {pct(card.get('internal_macro_f1'), 2)} |
| Accuracy, external datasets not trained on | {ext_line} |
| Accuracy under image degradations (mean) | {pct(card.get('robustness_mean_accuracy'), 2)} |
| Unfamiliar-item detection, AUROC | {pct(card.get('open_set_auroc'), 2)} |
| Unfamiliar items rejected | {pct(card.get('unknown_rejection_rate'), 2)} |
| Unfamiliar items wrongly auto-accepted | {pct(pu.get('accept_rate'), 2)} |
| Known items auto-accepted (internal test) | {pct(pi.get('accept_rate'), 2)} |
| Accuracy of auto-accepted known items | {pct(pi.get('accepted_accuracy'), 2)} |
| Calibration error (ECE), before / after | {pct(card.get('ece_before'), 2)} / {pct(card.get('ece_after'), 2)} |

Images: {dc.get('train', '?')} train, {dc.get('val', '?')} validation, {dc.get('test', '?')} test,
{dc.get('external', '?')} external, {dc.get('oe', '?')} outlier-exposure images.
The int8 model was re-checked and its thresholds re-fitted separately; the numbers above are for the
full-precision run unless stated otherwise in `model_card.json`.

## Limitations

* **Open-set detection is the weak spot.** Batteries, electronics and footwear were shown during training
  (only {dc.get('oe', '?')} images) and are rejected reasonably well. A family held out completely
  (textiles) is often accepted as a known class, and in this run a plain ConvNeXt-Tiny baseline
  rejected unfamiliar items more reliably. See the GitHub repository for the full comparison.
* Accuracy on datasets it was not trained on is far below the internal test accuracy, and confidence is
  less reliable there.
* Research prototype. Not a certified sorting system and not for safety-critical use.

## Licence and data

{WEIGHTS_LICENSE_NOTE}

Training data came from public datasets that each keep their own licence; the table is in the
dataset card and in the GitHub repository. No dataset images are included here.
"""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo-id", required=True)
    ap.add_argument("--from-space", default=None, help="download web/model/* from this Space instead of ./web/model")
    ap.add_argument("--model-dir", default=str(ROOT / "web" / "model"))
    ap.add_argument("--fp32", default=None)
    ap.add_argument("--weights", default=None)
    ap.add_argument("--build-dir", default=None)
    ap.add_argument("--private", action="store_true")
    ap.add_argument("--allow-smoke", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    out = Path(args.build_dir) if args.build_dir else Path(tempfile.mkdtemp(prefix="taranet_model_repo_"))
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)

    names = ["model.onnx", "calibration.json", "model_card.json"]
    if args.from_space:
        from huggingface_hub import hf_hub_download
        for n in names:
            src = hf_hub_download(args.from_space, f"model/{n}", repo_type="space")
            shutil.copy(src, out / n)
    else:
        for n in names:
            shutil.copy(Path(args.model_dir) / n, out / n)
    if args.fp32:
        shutil.copy(args.fp32, out / "model_fp32.onnx")
    if args.weights:
        shutil.copy(args.weights, out / "model.pt")

    card = json.loads((out / "model_card.json").read_text())
    cal = json.loads((out / "calibration.json").read_text())
    if str(card.get("run", "")).startswith("smoke") and not args.allow_smoke:
        sys.exit(f"Refusing: model_card.json is from '{card.get('run')}' (mock data). Use --from-space or the real "
                 "web/model files, or pass --allow-smoke to test the script.")
    (out / "README.md").write_text(render_model_card(card, cal, bool(args.fp32), bool(args.weights)), encoding="utf-8")
    size = sum(p.stat().st_size for p in out.iterdir()) / 1e6
    print(f"built model repo folder {out} ({size:.1f} MB): {sorted(p.name for p in out.iterdir())}")
    if args.dry_run:
        return

    from huggingface_hub import HfApi
    api = HfApi()
    api.create_repo(args.repo_id, repo_type="model", private=args.private, exist_ok=True)
    api.upload_folder(folder_path=str(out), repo_id=args.repo_id, repo_type="model",
                      commit_message="Add TaraNet model, calibration and model card")
    print(f"done: https://huggingface.co/{args.repo_id}")


if __name__ == "__main__":
    main()
