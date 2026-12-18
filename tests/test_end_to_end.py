"""Whole pipeline on mock data: prepare -> train -> calibrate -> evaluate -> export -> predict.

Checks that the pipeline *works* (files, keys, leakage handling, decisions),
not how accurate a model trained for 2 epochs on mock images is.
"""

import json

import numpy as np
from PIL import Image

from taranet.config import load_config
from taranet.inference import TaraNetPredictor
from taranet.pipeline.calibrate import calibrate
from taranet.pipeline.evaluate import evaluate
from taranet.pipeline.export import export
from taranet.pipeline.train import train


def test_data_preparation(mock_prepared):
    df, report = mock_prepared["manifest"], mock_prepared["report"]
    assert set(df["usage"]) >= {"train", "val", "test", "external", "oe", "unknown_test", "external_unknown"}
    # the three exact TrashNet copies planted in RealWaste are removed from external validation
    assert report["dropped"]["realwaste"]["leak: duplicate of a training-source image"] == 3
    # the corrupted and the tiny file are rejected
    reasons = " ".join(report["dropped"]["trashnet"])
    assert "unreadable" in reasons and "too_small" in reasons
    # groups never straddle splits; TACO crops of one photo stay together
    train_src = df[df["role"] == "train"]
    assert (train_src.groupby("group")["split"].nunique() == 1).all()
    taco = df[df["dataset"] == "taco"]
    assert (taco.groupby("orig_path")["split"].nunique() == 1).all()
    # the held-out family never appears in outlier exposure
    assert "textile" not in set(df.loc[df["usage"] == "oe", "fine"])


def test_train_calibrate_evaluate_export_predict(mock_prepared, repo_root, tmp_path):
    cfg = load_config([repo_root / "configs/taranet.yaml", repo_root / "configs/smoke.yaml"], ["train.epochs=2"])
    run_dir = tmp_path / "run"
    data_dir = mock_prepared["data_dir"]
    summary = train(cfg, data_dir, run_dir, "cpu")
    assert summary["epochs_run"] == 2 and (run_dir / "best.pt").exists()

    rep = calibrate(str(run_dir), str(data_dir), "cpu")
    assert 0.2 <= rep["temperature"] <= 10 and rep["tau_reject"] < rep["tau_accept"]

    res = evaluate(str(run_dir), str(data_dir), "cpu")
    for key in ("internal", "external", "robustness", "open_set", "calibration", "selective"):
        assert key in res
    assert set(res["external"]) == {"realwaste", "garbage_classification"}
    assert res["open_set"]["by_family"]["textile"]["seen_in_training_as_outlier"] is False
    json.loads((run_dir / "results.json").read_text())
    assert (run_dir / "plots" / "reliability.png").exists()

    art = export(str(run_dir), str(data_dir), str(tmp_path / "artifacts"), str(tmp_path / "examples"))
    pred = TaraNetPredictor.from_dir(art)
    img = Image.fromarray(np.random.default_rng(0).integers(0, 255, (90, 120, 3), dtype=np.uint8))
    out = pred.predict(img, with_cam=True)
    assert out["decision"] in {"accept", "review", "reject"}
    assert abs(sum(out["probabilities"].values()) - 1) < 1e-4
    assert set(out["cams"]) == {"semantic", "material"}
