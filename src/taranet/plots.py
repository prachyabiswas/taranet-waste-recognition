"""Figures used in the results section (confusion matrix, reliability
diagram, risk-coverage, open-set score distributions, robustness)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

BLUE, ORANGE, GREY, RED = "#2f6db3", "#e07b39", "#8c8c8c", "#c0392b"


def _save(fig, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def confusion_matrix_plot(cm: list[list[int]], classes: list[str], path, title: str) -> None:
    cm = np.asarray(cm, dtype=float)
    norm = cm / np.clip(cm.sum(axis=1, keepdims=True), 1, None)
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(classes)), classes, rotation=40, ha="right")
    ax.set_yticks(range(len(classes)), classes)
    for i in range(len(classes)):
        for j in range(len(classes)):
            if cm[i, j] > 0:
                ax.text(j, i, f"{int(cm[i, j])}", ha="center", va="center", fontsize=8,
                        color="white" if norm[i, j] > 0.55 else "black")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title, fontsize=10)
    fig.colorbar(im, ax=ax, fraction=0.046, label="Row-normalised")
    _save(fig, path)


def reliability_plot(bins_before: dict, bins_after: dict, ece_before: float, ece_after: float, path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.8), sharey=True)
    for ax, bins, ece, title in ((axes[0], bins_before, ece_before, "Before temperature scaling"),
                                 (axes[1], bins_after, ece_after, "After temperature scaling")):
        edges = np.asarray(bins["edges"])
        centers = (edges[:-1] + edges[1:]) / 2
        width = edges[1] - edges[0]
        count = np.asarray(bins["count"])
        acc = np.where(count > 0, bins["accuracy"], np.nan)
        ax.bar(centers, acc, width=width * 0.95, color=BLUE, alpha=0.8, label="Observed accuracy")
        ax.plot([0, 1], [0, 1], "--", color=GREY, label="Perfect calibration")
        ax.set_title(f"{title}\nECE = {100 * ece:.2f}%", fontsize=10)
        ax.set_xlabel("Predicted confidence")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
    axes[0].set_ylabel("Accuracy")
    axes[0].legend(fontsize=8, loc="upper left")
    _save(fig, path)


def risk_coverage_plot(curves: dict[str, tuple[np.ndarray, np.ndarray]], path, operating_point=None) -> None:
    fig, ax = plt.subplots(figsize=(5, 3.8))
    for (name, (cov, risk)), color in zip(curves.items(), [BLUE, ORANGE, GREY, RED]):
        ax.plot(cov * 100, risk * 100, color=color, label=name)
    if operating_point is not None:
        ax.scatter([operating_point[0] * 100], [operating_point[1] * 100], color=RED, zorder=5,
                   label="Deployed ACCEPT threshold")
    ax.set_xlabel("Coverage (% of images decided automatically)")
    ax.set_ylabel("Risk (% errors among them)")
    ax.set_xlim(0, 100)
    ax.set_ylim(bottom=0)
    ax.legend(fontsize=8)
    ax.set_title("Risk-coverage (internal test, known classes)", fontsize=10)
    _save(fig, path)


def score_histogram(known: np.ndarray, unknown: np.ndarray, threshold: float, path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(5.4, 3.6))
    lo = np.nanmin(np.r_[known, unknown]) if len(unknown) else np.nanmin(known)
    hi = np.nanmax(np.r_[known, unknown]) if len(unknown) else np.nanmax(known)
    bins = np.linspace(lo, hi, 40)
    ax.hist(known, bins=bins, alpha=0.65, color=BLUE, density=True, label=f"Known waste (n={len(known)})")
    if len(unknown):
        ax.hist(unknown, bins=bins, alpha=0.65, color=ORANGE, density=True, label=f"Unknown waste (n={len(unknown)})")
    ax.axvline(threshold, color=RED, ls="--", label="Unknown threshold")
    ax.set_xlabel("Open-set score (higher = less like any known class)")
    ax.set_ylabel("Density")
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=8)
    _save(fig, path)


def robustness_plot(names: list[str], accs: list[float], clean_acc: float, path) -> None:
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.bar(range(len(names)), np.asarray(accs) * 100, color=BLUE)
    ax.axhline(clean_acc * 100, color=RED, ls="--", label=f"Clean accuracy {100 * clean_acc:.1f}%")
    ax.set_xticks(range(len(names)), [n.replace("_", " ") for n in names], rotation=35, ha="right")
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 100)
    ax.legend(fontsize=8)
    ax.set_title("Accuracy under visual degradation (severity 3)", fontsize=10)
    _save(fig, path)


def training_curves(history: list[dict], path) -> None:
    ep = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.2))
    axes[0].plot(ep, [h["loss"] for h in history], color=BLUE, label="train loss")
    axes[0].plot(ep, [h["val_nll"] for h in history], color=ORANGE, label="val NLL")
    axes[0].set_xlabel("Epoch")
    axes[0].legend(fontsize=8)
    axes[1].plot(ep, [h["train_acc"] for h in history], color=BLUE, label="train acc (clean view)")
    axes[1].plot(ep, [h["val_acc"] for h in history], color=ORANGE, label="val acc")
    axes[1].plot(ep, [h["val_macro_f1"] for h in history], color=GREY, label="val macro-F1")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylim(0, 1)
    axes[1].legend(fontsize=8)
    _save(fig, path)
