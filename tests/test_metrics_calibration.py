import numpy as np

from taranet.calibration import Calibrator, fit_calibrator, fit_temperature
from taranet.metrics import (aurc, auroc, brier_score, expected_calibration_error, fpr_at_tpr, risk_at_coverages,
                             softmax)


def test_ece_zero_when_perfectly_calibrated():
    rng = np.random.default_rng(0)
    conf = rng.uniform(0.2, 1.0, 200000)
    correct = (rng.uniform(size=conf.size) < conf).astype(float)
    assert expected_calibration_error(conf, correct) < 0.01


def test_ece_detects_overconfidence():
    conf = np.full(1000, 0.95)
    correct = np.r_[np.ones(700), np.zeros(300)]
    assert abs(expected_calibration_error(conf, correct) - 0.25) < 1e-9


def test_brier():
    probs = np.array([[1.0, 0.0], [0.5, 0.5]])
    assert brier_score(probs, np.array([0, 1])) == 0.25


def test_auroc_and_fpr():
    known, unknown = np.arange(100.0), np.arange(100.0) + 1000
    assert auroc(known, unknown) == 1.0
    assert fpr_at_tpr(known, unknown) == 0.0
    assert abs(auroc(known, known.copy()) - 0.5) < 1e-9


def test_risk_coverage():
    conf = np.array([0.9, 0.8, 0.7, 0.6])
    correct = np.array([1.0, 1.0, 0.0, 0.0])
    r = risk_at_coverages(conf, correct, (1.0, 0.5))
    assert r["100"]["risk"] == 0.5 and r["50"]["risk"] == 0.0
    assert aurc(conf, correct) == np.mean([0, 0, 1 / 3, 0.5])


def test_temperature_recovers_overconfidence():
    rng = np.random.default_rng(0)
    n, k, true_t = 20000, 5, 2.5
    base = rng.normal(0, 2, (n, k))
    y = np.array([rng.choice(k, p=p) for p in softmax(base)])
    t = fit_temperature(base * true_t, y)  # logits made 2.5x too sharp
    assert abs(t - true_t) < 0.15


def test_calibrator_end_to_end_and_roundtrip():
    rng = np.random.default_rng(1)
    n, k, d = 600, 3, 8
    centers = rng.normal(0, 1, (k, d)) * 3
    y = rng.integers(0, k, n)
    feats = centers[y] + rng.normal(0, 1, (n, d))
    logits = 4 * feats @ centers.T / np.linalg.norm(centers, axis=1)
    cal, rep = fit_calibrator(logits, feats, y, y, feats, y, np.eye(k, dtype=np.float32),
                              {"target_risk": 0.05, "min_count": 10})
    assert 0 <= cal.tau_reject < cal.tau_accept <= 1.0 + 1e-6
    assert abs(rep["val_known_flagged_unknown"] - 0.05) < 0.02
    # far-away features must look more "unknown" than in-distribution ones
    out = cal.predict(logits[:50], feats[:50])
    far = cal.predict(logits[:50] * 0, feats[:50] * 0 + rng.normal(0, 1, (50, d)) * 10)
    assert far["open_set_score"].mean() > out["open_set_score"].mean()
    clone = Calibrator.from_dict({**cal.to_dict(), "label_space": {"ignored": True}})
    assert np.allclose(clone.predict(logits, feats)["probs"], cal.predict(logits, feats)["probs"])
