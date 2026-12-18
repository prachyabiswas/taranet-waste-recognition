"""Hub upload helpers: model card honesty, smoke-run guard, dataset card without local paths."""

import importlib.util
import json
import subprocess
import sys

import pandas as pd


def _load(repo_root, rel, name):
    sys.path.insert(0, str(repo_root / "deploy"))
    spec = importlib.util.spec_from_file_location(name, repo_root / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_model_card_uses_numbers_from_json(repo_root):
    mod = _load(repo_root, "deploy/push_model_repo.py", "push_model_repo")
    card = {"run": "r1", "internal_accuracy": 0.9659, "internal_macro_f1": 0.9219, "external": {"realwaste": 0.5},
            "open_set_auroc": 0.8, "unknown_rejection_rate": 0.6555, "policy_unknown": {"accept_rate": 0.3077},
            "policy_internal": {}, "ece_before": 0.0265, "ece_after": 0.0055, "data_counts": {"oe": 171},
            "web_model": {"size_mb_web": 49.0}}
    text = mod.render_model_card(card, {"classes": ["plastic", "paper"], "img_size": 64}, False, False)
    assert "96.59%" in text and "65.55%" in text and "30.77%" in text
    assert "license: other" in text and "non-commercial" in text.lower()
    assert "Limitations" in text and "weak spot" in text


def test_model_repo_refuses_smoke_run(repo_root, tmp_path):
    d = tmp_path / "m"
    d.mkdir()
    (d / "model.onnx").write_bytes(b"x")
    (d / "calibration.json").write_text(json.dumps({"classes": [], "img_size": 64}))
    (d / "model_card.json").write_text(json.dumps({"run": "smoke_taranet"}))
    r = subprocess.run([sys.executable, str(repo_root / "deploy" / "push_model_repo.py"), "--repo-id", "a/b",
                        "--model-dir", str(d), "--dry-run", "--build-dir", str(tmp_path / "out")],
                       capture_output=True, text=True)
    assert r.returncode != 0 and "smoke" in (r.stdout + r.stderr)


def test_dataset_card_has_no_local_paths(repo_root, tmp_path):
    mod = _load(repo_root, "scripts/make_dataset_card.py", "make_dataset_card")
    m = pd.DataFrame({
        "dataset": ["trashnet", "trashnet", "realwaste", "realwaste"],
        "orig_path": ["/kaggle/input/datasets/x/trashnet/glass/a.jpg", "/kaggle/input/datasets/x/trashnet/paper/b.jpg",
                      "/kaggle/input/datasets/y/RealWaste/Metal/c.jpg", "/kaggle/input/datasets/y/RealWaste/Plastic/d.jpg"],
        "source_label": ["glass", "paper", "Metal", "Plastic"], "coarse": ["glass", "paper", "metal", "plastic"],
        "fine": ["glass", "paper", "metal", "plastic"], "usage": ["train", "val", "external", "external"],
        "split": ["train", "val", "external", "external"], "md5": list("abcd"), "width": 64, "height": 64,
    })
    pub = mod.build_public_manifest(m)
    assert not pub["source_file"].str.startswith("/").any()
    assert "kaggle" not in pub.to_csv()
    card = mod.render_card(pub)
    assert "CC BY-NC-SA 4.0" in card and "CC BY 4.0" in card and "no images" in card.lower()
