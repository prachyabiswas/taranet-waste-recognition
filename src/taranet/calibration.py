"""Open-set recognition, temperature scaling and selective prediction
(proposal Steps 10, 12 and 13).

Everything here is fitted **after** training, on the validation split of
the *known* classes only. No unknown-waste image is used to pick a
threshold, so the open-set numbers reported on unseen categories are not
tuned on them.

Step 12, temperature scaling (Guo et al., 2017)
    P(y=k|x) = softmax(z / T). T is fitted by minimising NLL on validation
    data. It changes confidence, never the predicted class.

Step 10, open-set score (higher = less like any known class)
    energy = -T * logsumexp(z / T)                      (Liu et al., 2020)
    proto  = 1 - max_k cos(F_fused(x), mu_k)            mu_k = class prototype
    score  = w_e * zscore(energy) + w_p * zscore(proto)
    The two views are complementary: energy looks at the classifier's
    logits, proto at the geometry of the feature space. An image is flagged
    unknown if its score is above the 95th percentile of validation scores
    of known images (95% of known waste is kept).

Step 13, selective prediction
    ACCEPT  known and calibrated confidence >= tau_accept, where tau_accept
            is the loosest threshold whose validation error rate is
            <= target_risk (default 2%).
    REJECT  flagged unknown (out-of-taxonomy), or confidence <= tau_reject,
            the level below which the model is more often wrong than right.
    REVIEW  everything in between goes to a human.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
import torch

from .metrics import softmax

DECISIONS = ("accept", "review", "reject")


T_MIN, T_MAX = 0.2, 10.0


def fit_temperature(logits: np.ndarray, targets: np.ndarray, max_iter: int = 200) -> float:
    """NLL-optimal temperature, clipped to [0.2, 10]. The clip only matters on
    degenerate validation sets (e.g. 100% accuracy, where NLL keeps falling as
    T -> 0 and an unbounded fit would make every prediction look certain)."""
    mask = targets >= 0
    z = torch.tensor(logits[mask], dtype=torch.float64)
    y = torch.tensor(targets[mask], dtype=torch.long)
    log_t = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=max_iter, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(z / log_t.exp(), y)
        loss.backward()
        return loss

    opt.step(closure)
    return float(np.clip(log_t.exp().item(), T_MIN, T_MAX))


def class_prototypes(features: np.ndarray, coarse: np.ndarray, num_classes: int) -> np.ndarray:
    f = features / (np.linalg.norm(features, axis=1, keepdims=True) + 1e-12)
    protos = np.zeros((num_classes, f.shape[1]), dtype=np.float32)
    for k in range(num_classes):
        sel = f[coarse == k]
        if len(sel):
            mu = sel.mean(axis=0)
            protos[k] = mu / (np.linalg.norm(mu) + 1e-12)
    return protos


def _logsumexp(z: np.ndarray) -> np.ndarray:
    m = z.max(axis=1, keepdims=True)
    return (m + np.log(np.exp(z - m).sum(axis=1, keepdims=True)))[:, 0]


@dataclass
class Calibrator:
    temperature: float
    matrix: np.ndarray                 # output -> coarse aggregation
    prototypes: np.ndarray             # (num_coarse, feature_dim)
    stats: dict = field(default_factory=dict)
    weights: dict = field(default_factory=lambda: {"energy": 0.5, "proto": 0.5})
    unknown_threshold: float = float("inf")
    tpr_target: float = 0.95
    tau_accept: float = 0.9
    tau_reject: float = 0.0
    target_risk: float = 0.02

    # ----------------------------------------------------------- inference
    def probs(self, logits: np.ndarray, temperature: float | None = None) -> np.ndarray:
        t = self.temperature if temperature is None else temperature
        return softmax(logits, t) @ self.matrix

    def raw_scores(self, logits: np.ndarray, features: np.ndarray) -> dict:
        probs = self.probs(logits)
        energy = -self.temperature * _logsumexp(logits / self.temperature)
        f = features / (np.linalg.norm(features, axis=1, keepdims=True) + 1e-12)
        valid = np.linalg.norm(self.prototypes, axis=1) > 0
        cos = f @ self.prototypes[valid].T
        proto = 1.0 - cos.max(axis=1)
        return {"msp": 1.0 - probs.max(axis=1), "energy": energy, "proto": proto}

    def combine(self, raw: dict) -> np.ndarray:
        total = np.zeros_like(raw["energy"], dtype=np.float64)
        for name, w in self.weights.items():
            st = self.stats[name]
            total += w * (raw[name] - st["mean"]) / (st["std"] + 1e-12)
        return total

    def predict(self, logits: np.ndarray, features: np.ndarray) -> dict:
        probs = self.probs(logits)
        raw = self.raw_scores(logits, features)
        score = self.combine(raw)
        conf = probs.max(axis=1)
        is_unknown = score > self.unknown_threshold
        decision = np.where(is_unknown | (conf <= self.tau_reject), 2, np.where(conf >= self.tau_accept, 0, 1))
        return {"probs": probs, "pred": probs.argmax(axis=1), "confidence": conf, "open_set_score": score,
                "is_unknown": is_unknown, "decision": decision, **{f"score_{k}": v for k, v in raw.items()}}

    # ---------------------------------------------------------- persistence
    def to_dict(self) -> dict:
        d = asdict(self)
        d["matrix"] = self.matrix.tolist()
        d["prototypes"] = self.prototypes.tolist()
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Calibrator":
        fields = set(cls.__dataclass_fields__)
        d = {k: v for k, v in d.items() if k in fields}
        d["matrix"] = np.asarray(d["matrix"], dtype=np.float32)
        d["prototypes"] = np.asarray(d["prototypes"], dtype=np.float32)
        return cls(**d)


def _accept_threshold(conf: np.ndarray, correct: np.ndarray, target_risk: float, min_count: int) -> float:
    order = np.argsort(-conf, kind="stable")
    c_sorted, err = conf[order], 1.0 - correct[order]
    k = np.arange(1, len(order) + 1)
    risk = np.cumsum(err) / k
    ok = np.where((risk <= target_risk) & (k >= min(min_count, len(order))))[0]
    if len(ok) == 0:
        return float(c_sorted[0] + 1e-6)  # nothing meets the target: no automatic acceptance
    return float(c_sorted[ok.max()])


def _reject_threshold(conf: np.ndarray, correct: np.ndarray, min_count: int) -> float:
    order = np.argsort(conf, kind="stable")
    c_sorted, corr = conf[order], correct[order]
    k = np.arange(1, len(order) + 1)
    cum_acc = np.cumsum(corr) / k
    bad = np.where((cum_acc < 0.5) & (k >= min(min_count, len(order))))[0]
    return float(c_sorted[bad.max()]) if len(bad) else 0.0


def fit_calibrator(val_logits: np.ndarray, val_features: np.ndarray, val_targets: np.ndarray,
                   val_coarse: np.ndarray, proto_features: np.ndarray, proto_coarse: np.ndarray,
                   matrix: np.ndarray, cfg: dict) -> tuple[Calibrator, dict]:
    temperature = fit_temperature(val_logits, val_targets) if cfg.get("temperature_scaling", True) else 1.0
    protos = class_prototypes(proto_features, proto_coarse, matrix.shape[1])
    cal = Calibrator(temperature=temperature, matrix=matrix.astype(np.float32), prototypes=protos,
                     weights=dict(cfg.get("score_weights", {"energy": 0.5, "proto": 0.5})),
                     tpr_target=cfg.get("tpr_target", 0.95), target_risk=cfg.get("target_risk", 0.02))

    raw = cal.raw_scores(val_logits, val_features)
    cal.stats = {k: {"mean": float(v.mean()), "std": float(v.std())} for k, v in raw.items()}
    score = cal.combine(raw)
    cal.unknown_threshold = float(np.quantile(score, cal.tpr_target))

    probs = cal.probs(val_logits)
    conf = probs.max(axis=1)
    correct = (probs.argmax(axis=1) == val_coarse).astype(float)
    min_count = int(cfg.get("min_count", 30))
    cal.tau_accept = _accept_threshold(conf, correct, cal.target_risk, min_count)
    cal.tau_reject = min(_reject_threshold(conf, correct, min_count), cal.tau_accept - 1e-6)

    probs_t1 = cal.probs(val_logits, temperature=1.0)
    report = {"temperature": temperature,
              "val_nll_before": float(-np.mean(np.log(np.clip(probs_t1[np.arange(len(val_coarse)), val_coarse], 1e-12, 1)))),
              "val_nll_after": float(-np.mean(np.log(np.clip(probs[np.arange(len(val_coarse)), val_coarse], 1e-12, 1)))),
              "unknown_threshold": cal.unknown_threshold, "tau_accept": cal.tau_accept, "tau_reject": cal.tau_reject,
              "val_known_flagged_unknown": float(np.mean(score > cal.unknown_threshold))}
    return cal, report
