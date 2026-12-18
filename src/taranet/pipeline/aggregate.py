"""Collect every ``runs/*/results.json`` into the comparison tables and
figures of the results section (Tables 4.3-4.10), as Markdown + CSV.

    python scripts/aggregate_results.py --runs-dir runs --out docs/RESULTS.md

Only experiments that were actually run appear. Nothing is filled in by hand.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .experiments import EXPERIMENTS  # noqa: E402


def _p(x):
    return np.nan if x is None else 100.0 * x


def load_runs(runs_dir: Path) -> dict[str, dict]:
    """Runs in a stable order: TaraNet, then baselines and ablations in EXPERIMENTS order."""
    order = {name: i for i, name in enumerate(EXPERIMENTS)}
    files = sorted(runs_dir.glob("*/results.json"), key=lambda f: (order.get(f.parent.name, len(order)), f.parent.name))
    return {f.parent.name: json.loads(f.read_text()) for f in files}


def label(name: str) -> str:
    return EXPERIMENTS[name][2] if name in EXPERIMENTS else name


def summary_frame(runs: dict) -> pd.DataFrame:
    rows = []
    for name, r in runs.items():
        ext = r.get("external", {})
        os_ = r.get("open_set", {})
        cal = r["calibration"]
        rows.append({
            "run": name, "model": label(name),
            "internal_acc": _p(r["internal"]["accuracy"]), "internal_macro_f1": _p(r["internal"]["macro_f1"]),
            **{f"{ds}_acc": _p(m["accuracy"]) for ds, m in ext.items()},
            "external_mean_acc": _p(r.get("external_mean_accuracy")),
            "robust_mean_acc": _p(r.get("robustness_mean_accuracy")),
            "robust_mean_drop": _p(r.get("robustness_mean_drop")),
            "auroc_msp": _p(os_.get("scores", {}).get("msp", {}).get("auroc")),
            "auroc_combined": _p(os_.get("scores", {}).get("combined", {}).get("auroc")),
            "unknown_rejection": _p(os_.get("unknown_rejection_rate")),
            "open_set_acc": _p(os_.get("open_set_accuracy")),
            "ece_before": _p(cal["internal_before"]["ece"]), "ece_after": _p(cal["internal_after"]["ece"]),
            "brier_before": cal["internal_before"]["brier"], "brier_after": cal["internal_after"]["brier"],
            "aurc": r["selective"]["aurc"],
            **{f"risk@{k}": _p(v["risk"]) for k, v in r["selective"]["risk_at_coverage"].items()},
            "unknown_auto_accepted": _p(r["selective"].get("policy_unknown", {}).get("accept_rate")),
        })
    return pd.DataFrame(rows)


def md_table(df: pd.DataFrame, cols: list[str], headers: list[str], bold_best: dict | None = None) -> str:
    df = df[[c for c in cols if c in df.columns]].copy()
    headers = [h for c, h in zip(cols, headers) if c in df.columns]
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    best = {}
    for c, mode in (bold_best or {}).items():
        if c in df and df[c].notna().any():
            best[c] = df[c].max() if mode == "max" else df[c].min()
    for _, row in df.iterrows():
        cells = []
        for c in df.columns:
            v = row[c]
            if isinstance(v, float):
                s = "n/a" if np.isnan(v) else (f"{v:.4f}" if c in ("aurc", "brier_before", "brier_after") else f"{v:.2f}")
                if c in best and not np.isnan(v) and np.isclose(v, best[c]):
                    s = f"**{s}**"
            else:
                s = str(v)
            cells.append(s)
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def comparison_plots(runs: dict, out_dir: Path) -> list[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    made = []
    main = {k: v for k, v in runs.items() if not k.startswith("ablation_")}
    if main:
        fig, ax = plt.subplots(figsize=(5.4, 3.8))
        for name, r in main.items():
            c = r["selective"].get("curve")
            if c:
                ax.plot(np.array(c["coverage"]) * 100, np.array(c["risk"]) * 100, lw=2.2 if name == "taranet" else 1.2,
                        label=label(name) if name != "taranet" else "TaraNet")
        ax.set_xlabel("Coverage (%)")
        ax.set_ylabel("Risk (%)")
        ax.set_title("Risk-coverage, internal test", fontsize=10)
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(out_dir / "risk_coverage_comparison.png", dpi=150)
        plt.close(fig)
        made.append("risk_coverage_comparison.png")

        degr = [k for k in next(iter(main.values()))["robustness"] if k != "clean"]
        if degr:
            fig, ax = plt.subplots(figsize=(8, 3.8))
            width = 0.8 / len(main)
            for i, (name, r) in enumerate(main.items()):
                accs = [100 * r["robustness"].get(d, {}).get("accuracy", np.nan) for d in ["clean", *degr]]
                ax.bar(np.arange(len(degr) + 1) + i * width, accs, width,
                       label="TaraNet" if name == "taranet" else label(name))
            ax.set_xticks(np.arange(len(degr) + 1) + 0.4 - width / 2, ["clean", *[d.replace("_", " ") for d in degr]],
                          rotation=35, ha="right")
            ax.set_ylabel("Accuracy (%)")
            ax.set_ylim(0, 100)
            ax.legend(fontsize=7, ncol=2)
            ax.set_title("Accuracy under visual degradation (severity 3)", fontsize=10)
            fig.tight_layout()
            fig.savefig(out_dir / "robustness_comparison.png", dpi=150)
            plt.close(fig)
            made.append("robustness_comparison.png")
    return made


def build_markdown(runs: dict, df: pd.DataFrame, figs: list[str], fig_rel: str) -> str:
    L = ["# Results", "",
         "Generated by `scripts/aggregate_results.py` from the `results.json` of each run. "
         "Every number comes from running the trained models on held-out data.", ""]
    main = df[~df["run"].str.startswith("ablation_")]
    abl = df[df["run"].str.startswith("ablation_") | (df["run"] == "taranet")]
    ext_cols = [c for c in df.columns if c.endswith("_acc") and c not in
                ("internal_acc", "external_mean_acc", "robust_mean_acc", "open_set_acc")]
    if len(main):
        L += ["## Main comparison (Tables 4.3 and 4.4)", "",
              md_table(main, ["model", "internal_acc", "internal_macro_f1", *ext_cols, "external_mean_acc"],
                       ["Model", "Internal acc.", "Internal macro-F1", *[c.replace("_acc", "") for c in ext_cols], "External mean"],
                       {"internal_acc": "max", "internal_macro_f1": "max", "external_mean_acc": "max"}), ""]
        L += ["## Robustness, open set, calibration, selective prediction (Tables 4.5, 4.7-4.9)", "",
              md_table(main, ["model", "robust_mean_acc", "robust_mean_drop", "auroc_msp", "auroc_combined",
                              "unknown_rejection", "ece_before", "ece_after", "aurc", "unknown_auto_accepted"],
                       ["Model", "Degraded mean acc.", "Mean drop", "AUROC (softmax)", "AUROC (TaraNet score)",
                        "Unknown rejected", "ECE before T", "ECE after T", "AURC", "Unknown auto-accepted"],
                       {"robust_mean_acc": "max", "robust_mean_drop": "min", "auroc_combined": "max",
                        "ece_after": "min", "aurc": "min", "unknown_auto_accepted": "min"}), ""]
        risk_cols = [c for c in df.columns if c.startswith("risk@")]
        L += ["## Risk at fixed coverage (Table 4.9)", "",
              md_table(main, ["model", *risk_cols], ["Model", *[c.replace("risk@", "risk @ ") + "% cov." for c in risk_cols]],
                       {c: "min" for c in risk_cols}), ""]
    if len(abl) > 1:
        L += ["## Ablation study (Table 4.6)", "",
              md_table(abl, ["model", "internal_acc", "internal_macro_f1", "external_mean_acc", "robust_mean_acc",
                             "auroc_combined", "ece_after"],
                       ["Configuration", "Internal acc.", "Macro-F1", "External mean", "Degraded mean", "Open-set AUROC",
                        "ECE after T"]), ""]
    for f in figs:
        L += [f"![{f}]({fig_rel}/{f})", ""]
    L += ["Per-run details (per-class scores, confusion matrices, per-family open-set results, reliability "
          "diagrams) are in each run's `results.md` and `plots/`.", ""]
    return "\n".join(L)


def aggregate(runs_dir: str, out: str) -> pd.DataFrame:
    runs = load_runs(Path(runs_dir))
    if not runs:
        raise SystemExit(f"No results.json found under {runs_dir}")
    df = summary_frame(runs)
    out_path = Path(out)
    fig_dir = out_path.parent / "figures"
    figs = comparison_plots(runs, fig_dir)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(build_markdown(runs, df, figs, "figures"), encoding="utf-8")
    df.to_csv(out_path.with_suffix(".csv"), index=False)
    print(f"wrote {out_path} and {out_path.with_suffix('.csv')} ({len(df)} runs)")
    return df


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs-dir", required=True)
    ap.add_argument("--out", default="docs/RESULTS.md")
    args = ap.parse_args(argv)
    aggregate(args.runs_dir, args.out)


if __name__ == "__main__":
    main()
