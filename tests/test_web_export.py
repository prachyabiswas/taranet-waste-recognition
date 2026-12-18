"""Browser deployment: ONNX export fidelity and JS/Python decision parity."""

import importlib.util
import json
import shutil
import subprocess

import numpy as np
import pytest
import torch

from taranet.calibration import DECISIONS, Calibrator
from taranet.models import build_model


def _load_export_module(repo_root):
    spec = importlib.util.spec_from_file_location("export_onnx", repo_root / "deploy" / "export_onnx.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_json_safe_replaces_non_finite(repo_root):
    mod = _load_export_module(repo_root)
    out = mod.json_safe({"a": float("nan"), "b": [1.0, float("inf")], "c": np.float32(2.5), "d": np.int64(3)}, inf_as=1e30)
    assert out == {"a": None, "b": [1.0, 1e30], "c": 2.5, "d": 3}
    json.dumps(out, allow_nan=False)  # browsers' JSON.parse rejects NaN/Infinity


def test_onnx_export_matches_torch(repo_root, tmp_path):
    pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    mod = _load_export_module(repo_root)
    torch.manual_seed(0)
    cfg = dict(type="taranet", semantic_backbone="resnet18", material_backbone="resnet18", pretrained=False,
               dim=32, heads=4)
    model = build_model(cfg, num_outputs=6, num_domains=3).eval()
    fp32, int8 = tmp_path / "m32.onnx", tmp_path / "m8.onnx"
    mod.export_fp32(model, 64, fp32)
    mod.quantize_int8(fp32, int8)
    x = torch.randn(3, 3, 64, 64)  # batch differs from the export dummy: dynamic batch works
    with torch.no_grad():
        ref = model(x)
    ref_logits = ref["logits"].numpy()
    scale = np.abs(ref_logits).max()
    # fp32 must match exactly; int8 error depends on the CPU's integer kernels
    # (VNNI vs AVX2 saturation), so it is checked relative to the logit range.
    for path, rel_tol in ((fp32, 1e-5), (int8, 0.1)):
        sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        logits, feats, gate = sess.run(None, {"image": x.numpy()})
        assert logits.shape == (3, 6) and feats.shape == (3, 32) and gate.shape == (3,)
        assert np.abs(logits - ref_logits).max() <= rel_tol * scale + 1e-4
        assert np.corrcoef(logits.ravel(), ref_logits.ravel())[0, 1] > 0.99
    assert np.allclose(gate, ref["gate"].numpy(), atol=0.05)


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js not installed")
def test_js_decisions_match_python(repo_root, tmp_path):
    rng = np.random.default_rng(0)
    n_out, n_cls, dim, n = 8, 6, 16, 400
    matrix = np.zeros((n_out, n_cls), np.float32)
    matrix[np.arange(n_out), np.arange(n_out) % n_cls] = 1.0  # two raw labels fold into coarse classes
    protos = rng.normal(size=(n_cls, dim)).astype(np.float32)
    protos /= np.linalg.norm(protos, axis=1, keepdims=True)
    protos[5] = 0.0  # a class without prototype must be ignored, as in Python
    cal = Calibrator(temperature=1.7, matrix=matrix, prototypes=protos,
                     stats={"energy": {"mean": -6.0, "std": 1.5}, "proto": {"mean": 0.4, "std": 0.2}},
                     weights={"energy": 0.5, "proto": 0.5}, unknown_threshold=0.8, tau_accept=0.85, tau_reject=0.35)
    logits = (rng.normal(size=(n, n_out)) * rng.uniform(0.5, 6, size=(n, 1))).astype(np.float32)
    feats = rng.normal(size=(n, dim)).astype(np.float32)
    py = cal.predict(logits, feats)

    cal_path, data_path = tmp_path / "cal.json", tmp_path / "data.json"
    cal_path.write_text(json.dumps(cal.to_dict()))
    data_path.write_text(json.dumps({"logits": logits.tolist(), "feats": feats.tolist()}))
    script = (
        f"const c=require({json.dumps(str(repo_root / 'web' / 'calib.js'))});"
        f"const cal=require({json.dumps(str(cal_path))});const d=require({json.dumps(str(data_path))});"
        "console.log(JSON.stringify(d.logits.map((l,i)=>c.postprocess(cal,l,d.feats[i]))));"
    )
    js = json.loads(subprocess.run(["node", "-e", script], capture_output=True, text=True, check=True).stdout)

    assert len(js) == n
    assert np.allclose([r["probs"] for r in js], py["probs"], atol=1e-5)
    assert np.allclose([r["score"] for r in js], py["open_set_score"], atol=1e-4)
    assert [r["decision"] for r in js] == [DECISIONS[int(d)] for d in py["decision"]]
    assert {r["decision"] for r in js} == set(DECISIONS)  # the random cases exercise all three decisions
