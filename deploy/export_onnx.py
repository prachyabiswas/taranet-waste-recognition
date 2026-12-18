"""Export TaraNet for in-browser inference (the static web app in web/).

    python deploy/export_onnx.py --artifacts app/artifacts --data-dir work/data --out web/model

1. Export the PyTorch model to ONNX with three outputs: logits, fused
   features (for the prototype open-set score) and the fusion gate.
2. Quantise the weights of all MatMul / Gemm layers to int8 (dynamic
   quantisation). Most of ConvNeXt's parameters sit in these layers, so the
   download shrinks several times while convolutions stay in float.
3. Check ONNX outputs against PyTorch on real images.
4. With --data-dir: re-fit temperature, prototypes and decision thresholds on
   the *int8 model's own* validation outputs, and measure the int8 model on the
   test split, unknown images and external datasets. The web app therefore
   makes calibrated decisions for exactly the model it runs, and the numbers it
   shows are measured on that model, not carried over from the float model.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from taranet.calibration import DECISIONS, Calibrator, fit_calibrator  # noqa: E402
from taranet.data.dataset import IMAGENET_MEAN, IMAGENET_STD, EvalDataset, load_image  # noqa: E402
from taranet.inference import TaraNetPredictor  # noqa: E402
from taranet.metrics import auroc, classification_metrics  # noqa: E402
from taranet.utils import load_json, log, save_json  # noqa: E402


class ExportWrapper(nn.Module):
    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, x):
        out = self.model(x)
        gate = out.get("gate", torch.zeros(x.shape[0], device=x.device))
        return out["logits"], out["features"], gate


def export_fp32(model: nn.Module, size: int, path: Path) -> None:
    wrapper = ExportWrapper(model).eval()
    dummy = torch.randn(1, 3, size, size)
    kwargs = dict(input_names=["image"], output_names=["logits", "features", "gate"],
                  dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}, "features": {0: "batch"},
                                "gate": {0: "batch"}}, opset_version=17)
    try:
        torch.onnx.export(wrapper, dummy, str(path), dynamo=False, **kwargs)
    except TypeError:  # older torch without the dynamo argument
        torch.onnx.export(wrapper, dummy, str(path), **kwargs)


def quantize_int8(src: Path, dst: Path) -> None:
    from onnxruntime.quantization import QuantType, quantize_dynamic
    quantize_dynamic(str(src), str(dst), weight_type=QuantType.QInt8, op_types_to_quantize=["MatMul", "Gemm"])


def session(path: Path):
    import onnxruntime as ort
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


def remap_paths(df: pd.DataFrame, data_dir: Path) -> pd.DataFrame:
    """Manifests store absolute paths from the machine that prepared the data.
    When the prepared folder is mounted elsewhere (e.g. a Kaggle notebook
    output used as input), point cached images at the new location."""
    def fix(p: str) -> str:
        if Path(p).exists():
            return p
        for marker in ("/images/", "/taco_crops/"):
            if marker in p:
                cand = data_dir / marker.strip("/") / p.split(marker, 1)[1]
                if cand.exists():
                    return str(cand)
        return p
    df = df.copy()
    df["path"] = [fix(p) for p in df["path"]]
    return df


def run_onnx(sess, df: pd.DataFrame, label_space, size: int, batch: int = 32, workers: int = 2) -> dict:
    from torch.utils.data import DataLoader
    loader = DataLoader(EvalDataset(df.reset_index(drop=True), label_space, size), batch_size=batch,
                        num_workers=workers)
    logits, feats, gates, targets, coarse = [], [], [], [], []
    for b in loader:
        lo, fe, ga = sess.run(None, {"image": b["image"].numpy()})
        logits.append(lo)
        feats.append(fe)
        gates.append(ga)
        targets.append(b["target"].numpy())
        coarse.append(b["coarse"].numpy())
    return {"logits": np.concatenate(logits), "features": np.concatenate(feats), "gate": np.concatenate(gates),
            "target": np.concatenate(targets), "coarse": np.concatenate(coarse)}


def sample(df: pd.DataFrame, n: int, seed: int = 0) -> pd.DataFrame:
    return df if len(df) <= n else df.sample(n, random_state=seed)


def json_safe(obj, inf_as: float | None = None):
    """Browsers' JSON.parse rejects NaN/Infinity. Non-finite numbers become
    null, or +/- inf_as when a finite stand-in is needed (thresholds)."""
    if isinstance(obj, dict):
        return {k: json_safe(v, inf_as) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v, inf_as) for v in obj]
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        if np.isfinite(v):
            return v
        if np.isinf(v) and inf_as is not None:
            return inf_as if v > 0 else -inf_as
        return None
    if isinstance(obj, np.integer):
        return int(obj)
    return obj


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--artifacts", default=str(ROOT / "app" / "artifacts"))
    ap.add_argument("--data-dir", default=None, help="Prepared data dir (manifest.csv) for re-calibration and checks")
    ap.add_argument("--examples", default=str(ROOT / "app" / "examples"))
    ap.add_argument("--out", default=str(ROOT / "web" / "model"))
    ap.add_argument("--no-quantize", action="store_true")
    ap.add_argument("--max-eval", type=int, default=2000, help="Cap per evaluation set for the int8 checks")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    pred = TaraNetPredictor.from_dir(args.artifacts, device="cpu")
    size = pred.img_size
    model = pred.model.float().eval()
    fp32_path, final_path = out / "model_fp32.onnx", out / "model.onnx"

    log("exporting ONNX (fp32)")
    export_fp32(model, size, fp32_path)
    if args.no_quantize:
        shutil.move(fp32_path, final_path)
        ref_path = final_path
    else:
        log("quantising MatMul/Gemm weights to int8")
        quantize_int8(fp32_path, final_path)
        ref_path = fp32_path
    report = {"img_size": size, "quantized": not args.no_quantize,
              "size_mb_fp32": round(ref_path.stat().st_size / 1e6, 1),
              "size_mb_web": round(final_path.stat().st_size / 1e6, 1)}
    log(f"model.onnx: {report['size_mb_web']} MB (fp32 {report['size_mb_fp32']} MB)")

    # ---- agreement with PyTorch on real images
    all_examples = sorted(Path(args.examples).glob("*.jpg")) if Path(args.examples).exists() else []
    exs = all_examples[:8]
    if exs:
        s_web, s_ref = session(final_path), session(ref_path)
        x = torch.cat([pred.preprocess(load_image(str(p)))[0] for p in exs])
        with torch.no_grad():
            t_logits = model(x)["logits"].numpy()
        r_logits = s_ref.run(None, {"image": x.numpy()})[0]
        w_logits = s_web.run(None, {"image": x.numpy()})[0]
        report["max_abs_diff_fp32_onnx_vs_torch"] = float(np.abs(r_logits - t_logits).max())
        report["max_abs_diff_web_vs_torch"] = float(np.abs(w_logits - t_logits).max())
        report["argmax_agreement_web_vs_torch_examples"] = float(np.mean(w_logits.argmax(1) == t_logits.argmax(1)))
        log(f"ONNX vs torch: fp32 max |diff| {report['max_abs_diff_fp32_onnx_vs_torch']:.2e}, "
            f"web max |diff| {report['max_abs_diff_web_vs_torch']:.3f}")

    old_cal = load_json(Path(args.artifacts) / "calibration.json")
    card = load_json(Path(args.artifacts) / "model_card.json") if (Path(args.artifacts) / "model_card.json").exists() else {}
    cal_dict = old_cal
    if args.data_dir:
        from taranet.pipeline.common import read_manifest
        data_dir = Path(args.data_dir)
        df = remap_paths(read_manifest(data_dir), data_dir)
        missing = (~df["path"].map(lambda p: Path(p).exists())).sum()
        if missing:
            log(f"WARNING: {missing} manifest images not found after path remapping; they are skipped")
            df = df[df["path"].map(lambda p: Path(p).exists())]
        sess = session(final_path)
        ls = pred.label_space
        log("running the web model on validation + prototype images to re-fit calibration")
        val = run_onnx(sess, df[df["usage"] == "val"], ls, size)
        tr = df[df["usage"] == "train"]
        proto_df = pd.concat([g.sample(min(len(g), 500), random_state=0) for _, g in tr.groupby("coarse")])
        proto = run_onnx(sess, proto_df, ls, size)
        ccfg = {"temperature_scaling": True, "score_weights": old_cal.get("weights", {"energy": 0.5, "proto": 0.5}),
                "tpr_target": old_cal.get("tpr_target", 0.95), "target_risk": old_cal.get("target_risk", 0.02),
                "min_count": 30}
        cal, cal_rep = fit_calibrator(val["logits"], val["features"], val["target"], val["coarse"],
                                      proto["features"], proto["coarse"], ls.matrix(), ccfg)
        report["recalibration"] = cal_rep

        log("measuring the web model on held-out data")
        test = run_onnx(sess, sample(df[df["usage"] == "test"], args.max_eval * 2), ls, size)
        pt = cal.predict(test["logits"], test["features"])
        m = classification_metrics(test["coarse"], pt["pred"], ls.coarse_classes)
        report["web_internal_accuracy"] = m["accuracy"]
        report["web_internal_macro_f1"] = m["macro_f1"]
        ext = run_onnx(sess, sample(df[df["usage"] == "external"], args.max_eval), ls, size)
        pe = cal.predict(ext["logits"], ext["features"])
        report["web_external_accuracy_sample"] = float(np.mean(pe["pred"] == ext["coarse"]))
        unk = run_onnx(sess, sample(df[df["usage"].isin(["unknown_test", "external_unknown"])], args.max_eval), ls, size)
        pu = cal.predict(unk["logits"], unk["features"])
        known_scores = np.r_[pt["open_set_score"], pe["open_set_score"]]
        report["web_open_set_auroc_sample"] = auroc(known_scores, pu["open_set_score"])
        report["web_unknown_rejection_sample"] = float(np.mean(pu["is_unknown"]))
        report["web_policy_unknown_sample"] = {f"{d}_rate": float(np.mean(pu["decision"] == i)) for i, d in enumerate(DECISIONS)}
        report["web_policy_internal"] = {f"{d}_rate": float(np.mean(pt["decision"] == i)) for i, d in enumerate(DECISIONS)}
        log(f"web model: internal acc {m['accuracy']:.4f} (float model {card.get('internal_accuracy', float('nan')):.4f}), "
            f"open-set AUROC {report['web_open_set_auroc_sample']:.4f}")
        cal_dict = cal.to_dict()
    else:
        report["recalibration"] = "not re-fitted (no --data-dir): thresholds of the float model are used"

    web_cal = {k: cal_dict[k] for k in Calibrator.__dataclass_fields__}
    web_cal.update({"classes": pred.label_space.coarse_classes, "img_size": size,
                    "mean": list(IMAGENET_MEAN), "std": list(IMAGENET_STD)})
    save_json(json_safe(web_cal, inf_as=1e30), out / "calibration.json")
    save_json(json_safe({**card, "web_model": report}), out / "model_card.json")
    if fp32_path.exists() and not args.no_quantize:
        fp32_path.unlink()

    # demo images, resized for the web
    ex_out = out.parent / "examples"
    if ex_out.exists():
        shutil.rmtree(ex_out)
    ex_out.mkdir(parents=True)
    names = []
    for p in all_examples:
        img = load_image(str(p))
        img.thumbnail((480, 480))
        img.save(ex_out / p.name, quality=88)
        names.append(p.name)
    with open(out.parent / "examples" / "index.json", "w", encoding="utf-8") as fh:
        json.dump(names, fh)
    log(f"web model written to {out}")


if __name__ == "__main__":
    main()
