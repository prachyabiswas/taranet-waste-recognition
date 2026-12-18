"""Full evaluation (proposal Steps 14-17, results Sections 4.4-4.11).

    python scripts/evaluate.py --run-dir runs/taranet --data-dir work/data

Produces ``results.json`` (every number), ``results.md`` (tables) and
``plots/`` in the run directory. Every number comes from running the model
on held-out data; nothing is typed in by hand.

1. Closed-set, internal test (known classes)        -> Sec. 4.4 / 4.5
2. External validation (datasets never trained on)  -> Step 14 / Sec. 4.6
3. Robustness under each degradation (severity 3)   -> Step 15 / Sec. 4.7
4. Open-set: known vs out-of-taxonomy waste          -> Step 16 / Sec. 4.9
5. Calibration before / after temperature scaling    -> Step 17 / Sec. 4.10
6. Selective prediction: risk-coverage + the deployed accept/review/reject
   policy, including how often unknown waste would be auto-accepted     -> Sec. 4.11
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from ..calibration import DECISIONS
from ..config import wrap
from ..metrics import (aurc, auroc, calibration_bins, calibration_metrics, classification_metrics, fpr_at_tpr,
                       risk_at_coverages, risk_coverage)
from ..plots import confusion_matrix_plot, reliability_plot, risk_coverage_plot, robustness_plot, score_histogram
from ..utils import get_device, log, save_json
from .common import infer_df, load_calibrator, load_checkpoint, read_manifest


def _policy_stats(pred: dict, y: np.ndarray | None) -> dict:
    d = pred["decision"]
    out = {f"{name}_rate": float(np.mean(d == i)) for i, name in enumerate(DECISIONS)}
    if y is not None and len(y):
        acc_mask = d == 0
        out["accepted_accuracy"] = float(np.mean(pred["pred"][acc_mask] == y[acc_mask])) if acc_mask.any() else float("nan")
        wrong = pred["pred"] != y
        out["errors_caught_by_review_or_reject"] = float(np.mean(d[wrong] != 0)) if wrong.any() else float("nan")
    return out


def evaluate(run_dir: str, data_dir: str, device_pref: str = "auto") -> dict:
    run_dir = Path(run_dir)
    plots = run_dir / "plots"
    device = get_device(device_pref)
    model, label_space, ckpt = load_checkpoint(run_dir, device)
    cfg = wrap(ckpt["config"])
    ecfg = cfg.get("evaluation", {})
    cal = load_calibrator(run_dir)
    classes = label_space.coarse_classes
    manifest = read_manifest(data_dir)
    res: dict = {"run": run_dir.name, "model": dict(cfg["model"]), "label_space": label_space.mode,
                 "temperature": cal.temperature}

    def run(df, degradation=None):
        out = infer_df(model, df, label_space, cfg, device, degradation, int(ecfg.get("severity", 3)))
        if not out:
            return None
        out["pred_info"] = cal.predict(out["logits"], out["features"])
        out["probs_t1"] = cal.probs(out["logits"], temperature=1.0)
        return out

    # ---------------------------------------------------------- 1. internal
    test_df = manifest[manifest["usage"] == "test"].reset_index(drop=True)
    log(f"internal test: {len(test_df)} images")
    test = run(test_df)
    y = test["coarse"]
    p = test["pred_info"]
    res["internal"] = classification_metrics(y, p["pred"], classes)
    res["internal"]["by_dataset"] = {
        ds: float(np.mean(p["pred"][np.asarray(idx)] == y[np.asarray(idx)]))
        for ds, idx in test_df.groupby("dataset").groups.items()}
    confusion_matrix_plot(res["internal"]["confusion_matrix"], classes, plots / "confusion_internal.png",
                          "Internal test (known classes)")
    if not np.all(np.isnan(test["gate"])):
        res["material_reliance_by_class"] = {c: float(np.nanmean(test["gate"][y == k]))
                                             for k, c in enumerate(classes) if np.any(y == k)}

    # ---------------------------------------------------------- 2. external
    res["external"] = {}
    ext_all = []
    for ds, g in manifest[manifest["usage"] == "external"].groupby("dataset"):
        out = run(g.reset_index(drop=True))
        m = classification_metrics(out["coarse"], out["pred_info"]["pred"], classes)
        res["external"][ds] = m
        confusion_matrix_plot(m["confusion_matrix"], classes, plots / f"confusion_external_{ds}.png",
                              f"External validation: {ds}")
        ext_all.append(out)
        log(f"external {ds}: n={m['n']} acc={m['accuracy']:.3f} macro-F1={m['macro_f1']:.3f}")
    if ext_all:
        res["external_mean_accuracy"] = float(np.mean([v["accuracy"] for v in res["external"].values()]))
        res["external_mean_macro_f1"] = float(np.mean([v["macro_f1"] for v in res["external"].values()]))

    # -------------------------------------------------------- 3. robustness
    res["robustness"] = {"clean": {"accuracy": res["internal"]["accuracy"], "macro_f1": res["internal"]["macro_f1"]}}
    for name in ecfg.get("degradations", []):
        out = run(test_df, degradation=name)
        m = classification_metrics(out["coarse"], out["pred_info"]["pred"], classes)
        res["robustness"][name] = {"accuracy": m["accuracy"], "macro_f1": m["macro_f1"],
                                   "drop": res["internal"]["accuracy"] - m["accuracy"]}
        log(f"robustness {name}: acc={m['accuracy']:.3f}")
    degr = [k for k in res["robustness"] if k != "clean"]
    if degr:
        res["robustness_mean_accuracy"] = float(np.mean([res["robustness"][k]["accuracy"] for k in degr]))
        res["robustness_mean_drop"] = float(np.mean([res["robustness"][k]["drop"] for k in degr]))
        robustness_plot(degr, [res["robustness"][k]["accuracy"] for k in degr], res["internal"]["accuracy"],
                        plots / "robustness.png")

    # ----------------------------------------------------------- 4. open set
    unk_parts = []
    for usage in ("unknown_test", "external_unknown"):
        g = manifest[manifest["usage"] == usage].reset_index(drop=True)
        if len(g):
            out = run(g)
            out["meta"] = g
            unk_parts.append(out)
    known_parts = [test] + ext_all
    k_scores = {s: np.concatenate([o["pred_info"][f"score_{s}"] for o in known_parts]) for s in ("msp", "energy", "proto")}
    k_scores["combined"] = np.concatenate([o["pred_info"]["open_set_score"] for o in known_parts])
    k_flag = np.concatenate([o["pred_info"]["is_unknown"] for o in known_parts])
    k_correct = np.concatenate([(o["pred_info"]["pred"] == o["coarse"]) for o in known_parts])
    if unk_parts:
        u_scores = {s: np.concatenate([o["pred_info"][f"score_{s}"] for o in unk_parts]) for s in ("msp", "energy", "proto")}
        u_scores["combined"] = np.concatenate([o["pred_info"]["open_set_score"] for o in unk_parts])
        u_flag = np.concatenate([o["pred_info"]["is_unknown"] for o in unk_parts])
        u_meta = pd.concat([o["meta"] for o in unk_parts], ignore_index=True)
        os_res = {"n_known": int(len(k_flag)), "n_unknown": int(len(u_flag)),
                  "scores": {s: {"auroc": auroc(k_scores[s], u_scores[s]), "fpr_at_95tpr": fpr_at_tpr(k_scores[s], u_scores[s])}
                             for s in k_scores},
                  "unknown_rejection_rate": float(u_flag.mean()),
                  "known_false_rejection_rate": float(k_flag.mean()),
                  "closed_set_accuracy": float(k_correct.mean()),
                  "open_set_accuracy": float(np.r_[k_correct & ~k_flag, u_flag].mean())}
        fam = {}
        for (family, seen), idx in u_meta.groupby(["fine", "unknown_family_seen_in_oe"]).groups.items():
            idx = np.asarray(list(idx))
            fam[str(family)] = {"n": int(len(idx)), "seen_in_training_as_outlier": bool(seen),
                                "auroc": auroc(k_scores["combined"], u_scores["combined"][idx]),
                                "rejection_rate": float(u_flag[idx].mean())}
        os_res["by_family"] = fam
        res["open_set"] = os_res
        score_histogram(k_scores["combined"], u_scores["combined"], cal.unknown_threshold, plots / "open_set_scores.png",
                        f"Open-set score, AUROC = {os_res['scores']['combined']['auroc']:.3f}")
        log(f"open-set: AUROC(combined)={os_res['scores']['combined']['auroc']:.3f} "
            f"unknown rejection={os_res['unknown_rejection_rate']:.3f}")
    else:
        log("no out-of-taxonomy images available: open-set evaluation skipped")

    # -------------------------------------------------------- 5. calibration
    nb = int(ecfg.get("ece_bins", 15))
    before = calibration_metrics(test["probs_t1"], y, nb)
    after = calibration_metrics(p["probs"], y, nb)
    res["calibration"] = {"internal_before": before, "internal_after": after}
    if ext_all:
        ey = np.concatenate([o["coarse"] for o in ext_all])
        res["calibration"]["external_before"] = calibration_metrics(np.concatenate([o["probs_t1"] for o in ext_all]), ey, nb)
        res["calibration"]["external_after"] = calibration_metrics(np.concatenate([o["pred_info"]["probs"] for o in ext_all]), ey, nb)
    corr_b = (test["probs_t1"].argmax(1) == y).astype(float)
    corr_a = (p["probs"].argmax(1) == y).astype(float)
    reliability_plot(calibration_bins(test["probs_t1"].max(1), corr_b, nb), calibration_bins(p["confidence"], corr_a, nb),
                     before["ece"], after["ece"], plots / "reliability.png")

    # -------------------------------------------------- 6. selective prediction
    coverages = tuple(ecfg.get("coverages", [1.0, 0.9, 0.8, 0.7, 0.6]))
    sel = {"aurc": aurc(p["confidence"], corr_a), "risk_at_coverage": risk_at_coverages(p["confidence"], corr_a, coverages),
           "policy_internal": _policy_stats(p, y), "tau_accept": cal.tau_accept, "tau_reject": cal.tau_reject}
    if ext_all:
        ep = {k: np.concatenate([o["pred_info"][k] for o in ext_all]) for k in ("decision", "pred")}
        sel["policy_external"] = _policy_stats(ep, np.concatenate([o["coarse"] for o in ext_all]))
    if unk_parts:
        ud = np.concatenate([o["pred_info"]["decision"] for o in unk_parts])
        sel["policy_unknown"] = {f"{name}_rate": float(np.mean(ud == i)) for i, name in enumerate(DECISIONS)}
    cov, risk = risk_coverage(p["confidence"], corr_a)
    grid = np.linspace(0.05, 1.0, 96)
    sel["curve"] = {"coverage": grid.tolist(),
                    "risk": [float(risk[max(0, int(np.ceil(g * len(risk))) - 1)]) for g in grid]}
    res["selective"] = sel
    acc_mask = p["confidence"] >= cal.tau_accept
    op = (float(acc_mask.mean()), float(1 - corr_a[acc_mask].mean())) if acc_mask.any() else None
    risk_coverage_plot({"TaraNet (calibrated confidence)": (cov, risk)}, plots / "risk_coverage.png", op)

    save_json(res, run_dir / "results.json")
    (run_dir / "results.md").write_text(results_markdown(res), encoding="utf-8")
    log(f"internal acc={res['internal']['accuracy']:.3f} macro-F1={res['internal']['macro_f1']:.3f} | "
        f"ECE {before['ece']:.3f} -> {after['ece']:.3f} | results -> {run_dir / 'results.md'}")
    return res


def pct(x) -> str:
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{100 * x:.2f}"


def results_markdown(r: dict) -> str:
    L = [f"# Results: `{r['run']}`", "",
         "All numbers below were produced by `scripts/evaluate.py` on held-out data.", ""]
    i = r["internal"]
    L += ["## Closed-set (internal test, known classes)", "",
          "| Accuracy | Macro precision | Macro recall | Macro-F1 | n |", "|---|---|---|---|---|",
          f"| {pct(i['accuracy'])} | {pct(i['macro_precision'])} | {pct(i['macro_recall'])} | {pct(i['macro_f1'])} | {i['n']} |", ""]
    L += ["Per class:", "", "| Class | Precision | Recall | F1 | Support |", "|---|---|---|---|---|"]
    L += [f"| {c} | {pct(v['precision'])} | {pct(v['recall'])} | {pct(v['f1'])} | {v['support']} |" for c, v in i["per_class"].items()]
    L += ["", "Accuracy by source dataset: " + ", ".join(f"{k} {pct(v)}%" for k, v in i["by_dataset"].items()), ""]
    if r.get("external"):
        L += ["## External validation (never used for training)", "", "| Dataset | Accuracy | Macro-F1 | n |", "|---|---|---|---|"]
        L += [f"| {ds} | {pct(m['accuracy'])} | {pct(m['macro_f1'])} | {m['n']} |" for ds, m in r["external"].items()]
        L += [f"| **mean** | {pct(r['external_mean_accuracy'])} | {pct(r['external_mean_macro_f1'])} | |", ""]
    rob = r.get("robustness", {})
    if len(rob) > 1:
        L += ["## Robustness (internal test, severity 3)", "", "| Condition | Accuracy | Drop vs clean |", "|---|---|---|"]
        L += [f"| {k} | {pct(v['accuracy'])} | {pct(v.get('drop', 0.0)) if k != 'clean' else '-'} |" for k, v in rob.items()]
        L += [f"| **mean over degradations** | {pct(r['robustness_mean_accuracy'])} | {pct(r['robustness_mean_drop'])} |", ""]
    if r.get("open_set"):
        o = r["open_set"]
        L += ["## Open-set recognition (known vs out-of-taxonomy waste)", "",
              f"Known images: {o['n_known']}, unknown images: {o['n_unknown']}.", "",
              "| Score | AUROC | FPR at 95% TPR |", "|---|---|---|"]
        L += [f"| {s} | {pct(v['auroc'])} | {pct(v['fpr_at_95tpr'])} |" for s, v in o["scores"].items()]
        L += ["", "| Closed-set acc. | Open-set acc. | Unknown rejection | Known false rejection |", "|---|---|---|---|",
              f"| {pct(o['closed_set_accuracy'])} | {pct(o['open_set_accuracy'])} | {pct(o['unknown_rejection_rate'])} | "
              f"{pct(o['known_false_rejection_rate'])} |", "",
              "| Unknown family | n | Seen as outlier in training | AUROC | Rejection rate |", "|---|---|---|---|---|"]
        L += [f"| {f} | {v['n']} | {'yes' if v['seen_in_training_as_outlier'] else 'no (novel)'} | {pct(v['auroc'])} | "
              f"{pct(v['rejection_rate'])} |" for f, v in o["by_family"].items()]
        L += [""]
    c = r["calibration"]
    L += ["## Confidence calibration", "", f"Fitted temperature T = {r['temperature']:.3f}", "",
          "| Set | ECE before | ECE after | Brier before | Brier after | Avg. confidence after | Accuracy |",
          "|---|---|---|---|---|---|---|",
          f"| internal | {pct(c['internal_before']['ece'])} | {pct(c['internal_after']['ece'])} | {c['internal_before']['brier']:.4f} | "
          f"{c['internal_after']['brier']:.4f} | {pct(c['internal_after']['avg_confidence'])} | {pct(c['internal_after']['accuracy'])} |"]
    if "external_before" in c:
        L += [f"| external | {pct(c['external_before']['ece'])} | {pct(c['external_after']['ece'])} | "
              f"{c['external_before']['brier']:.4f} | {c['external_after']['brier']:.4f} | "
              f"{pct(c['external_after']['avg_confidence'])} | {pct(c['external_after']['accuracy'])} |"]
    s = r["selective"]
    L += ["", "## Selective prediction", "", f"AURC (internal): {s['aurc']:.4f}", "",
          "| Coverage (%) | Risk (%) | Accuracy on accepted (%) |", "|---|---|---|"]
    L += [f"| {k} | {pct(v['risk'])} | {pct(v['accuracy'])} |" for k, v in s["risk_at_coverage"].items()]
    L += ["", f"Deployed policy: ACCEPT if confidence >= {s['tau_accept']:.3f}, REJECT if <= {s['tau_reject']:.3f} "
              "or flagged unknown, otherwise REVIEW.", "", "| Data | Accept | Review | Reject | Accuracy of accepted | Errors caught |",
          "|---|---|---|---|---|---|"]
    for name in ("policy_internal", "policy_external", "policy_unknown"):
        if name in s:
            v = s[name]
            L += [f"| {name.replace('policy_', '')} | {pct(v['accept_rate'])} | {pct(v['review_rate'])} | {pct(v['reject_rate'])} | "
                  f"{pct(v.get('accepted_accuracy'))} | {pct(v.get('errors_caught_by_review_or_reject'))} |"]
    if r.get("material_reliance_by_class"):
        L += ["", "## Fusion gate: how much each class relies on the material branch", "",
              "| Class | Mean material weight g |", "|---|---|"]
        L += [f"| {k} | {v:.3f} |" for k, v in r["material_reliance_by_class"].items()]
    return "\n".join(L) + "\n"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args(argv)
    evaluate(args.run_dir, args.data_dir, args.device)


if __name__ == "__main__":
    main()
