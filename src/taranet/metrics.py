"""Metrics for the four research problems (proposal Section 4.2).

* closed-set: accuracy, macro precision / recall / F1, confusion matrix
* open-set: AUROC (known vs unknown), FPR@95%TPR, unknown rejection rate,
  open-set accuracy
* calibration: ECE (equal-width bins), Brier score, NLL
* selective prediction: risk-coverage curve, AURC, risk at fixed coverage
"""

from __future__ import annotations

import math

import numpy as np
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support, roc_auc_score


def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    z = logits / temperature
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def coarse_probs(logits: np.ndarray, temperature: float, matrix: np.ndarray) -> np.ndarray:
    return softmax(logits, temperature) @ matrix


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray, class_names: list[str]) -> dict:
    labels = list(range(len(class_names)))
    present = sorted(set(np.asarray(y_true).tolist()))
    p, r, f1, support = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    # Macro averages over classes that actually occur in this evaluation set.
    idx = [i for i in labels if i in present]
    return {
        "n": int(len(y_true)),
        "accuracy": float(np.mean(y_true == y_pred)) if len(y_true) else float("nan"),
        "macro_precision": float(np.mean(p[idx])) if idx else float("nan"),
        "macro_recall": float(np.mean(r[idx])) if idx else float("nan"),
        "macro_f1": float(np.mean(f1[idx])) if idx else float("nan"),
        "per_class": {class_names[i]: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f1[i]),
                                       "support": int(support[i])} for i in labels},
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


def calibration_bins(confidence: np.ndarray, correct: np.ndarray, n_bins: int = 15) -> dict:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ids = np.clip(np.digitize(confidence, edges[1:-1], right=True), 0, n_bins - 1)
    acc, conf, count = np.zeros(n_bins), np.zeros(n_bins), np.zeros(n_bins, dtype=int)
    for b in range(n_bins):
        mask = ids == b
        count[b] = mask.sum()
        if count[b]:
            acc[b] = correct[mask].mean()
            conf[b] = confidence[mask].mean()
    return {"edges": edges.tolist(), "accuracy": acc.tolist(), "confidence": conf.tolist(), "count": count.tolist()}


def expected_calibration_error(confidence: np.ndarray, correct: np.ndarray, n_bins: int = 15) -> float:
    bins = calibration_bins(confidence, correct, n_bins)
    n = max(len(confidence), 1)
    return float(sum(c / n * abs(a - k) for a, k, c in zip(bins["accuracy"], bins["confidence"], bins["count"])))


def brier_score(probs: np.ndarray, y: np.ndarray) -> float:
    onehot = np.zeros_like(probs)
    onehot[np.arange(len(y)), y] = 1.0
    return float(np.mean(np.sum((probs - onehot) ** 2, axis=1)))


def nll(probs: np.ndarray, y: np.ndarray, eps: float = 1e-12) -> float:
    return float(-np.mean(np.log(np.clip(probs[np.arange(len(y)), y], eps, 1.0))))


def calibration_metrics(probs: np.ndarray, y: np.ndarray, n_bins: int = 15) -> dict:
    conf = probs.max(axis=1)
    correct = (probs.argmax(axis=1) == y).astype(float)
    return {"ece": expected_calibration_error(conf, correct, n_bins), "brier": brier_score(probs, y),
            "nll": nll(probs, y), "avg_confidence": float(conf.mean()), "accuracy": float(correct.mean())}


# ----------------------------------------------------------------- open set
def auroc(known_scores: np.ndarray, unknown_scores: np.ndarray) -> float:
    """Higher score = more likely unknown. 0.5 = chance, 1.0 = perfect separation."""
    if len(known_scores) == 0 or len(unknown_scores) == 0:
        return float("nan")
    y = np.r_[np.zeros(len(known_scores)), np.ones(len(unknown_scores))]
    return float(roc_auc_score(y, np.r_[known_scores, unknown_scores]))


def fpr_at_tpr(known_scores: np.ndarray, unknown_scores: np.ndarray, tpr: float = 0.95) -> float:
    """Fraction of unknowns still accepted as known when 95% of knowns are accepted."""
    if len(known_scores) == 0 or len(unknown_scores) == 0:
        return float("nan")
    thr = np.quantile(known_scores, tpr)
    return float(np.mean(unknown_scores <= thr))


# ------------------------------------------------------- selective prediction
def risk_coverage(confidence: np.ndarray, correct: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(-confidence, kind="stable")
    errors = 1.0 - correct[order]
    k = np.arange(1, len(order) + 1)
    return k / len(order), np.cumsum(errors) / k


def aurc(confidence: np.ndarray, correct: np.ndarray) -> float:
    _, risk = risk_coverage(confidence, correct)
    return float(risk.mean()) if len(risk) else float("nan")


def risk_at_coverages(confidence: np.ndarray, correct: np.ndarray,
                      coverages=(1.0, 0.9, 0.8, 0.7, 0.6)) -> dict:
    cov, risk = risk_coverage(confidence, correct)
    out = {}
    for c in coverages:
        k = max(1, math.ceil(c * len(cov)))
        out[f"{int(round(c * 100))}"] = {"risk": float(risk[k - 1]), "accuracy": float(1 - risk[k - 1])}
    return out
