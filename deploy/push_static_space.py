"""Publish the in-browser demo (web/) as a free static Hugging Face Space.

    python deploy/export_onnx.py --artifacts app/artifacts --data-dir work/data
    HF_TOKEN=... python deploy/push_static_space.py --space-id <user>/TaraNet

Hugging Face hosts static Spaces free of charge, while Gradio and Docker
Spaces on free CPU need a PRO subscription. The static page needs no server:
the browser downloads the int8 ONNX model once and runs it with ONNX Runtime
Web (WebAssembly).

The ONNX Runtime Web files are taken from the official npm package at a pinned
version, checked against the registry's sha512 integrity hash.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import os
import shutil
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ORT_FILES = ["ort.wasm.min.js", "ort-wasm-simd-threaded.mjs", "ort-wasm-simd-threaded.wasm"]
PAGE_FILES = ["index.html", "calib.js", "app.js", "style.css"]

SPACE_README = """---
title: TaraNet
colorFrom: green
colorTo: gray
sdk: static
app_file: index.html
pinned: false
license: mit
short_description: Waste sorting with calibrated accept, review and reject
custom_headers:
  cross-origin-embedder-policy: require-corp
  cross-origin-opener-policy: same-origin
  cross-origin-resource-policy: cross-origin
---

# TaraNet: waste recognition that knows when to say "not sure"

Six-class waste recognition (plastic, paper, glass, metal, organic, other) that
returns **accept**, **review** or **reject**, with calibrated confidence and
rejection of item types it was not trained to sort.

The model runs entirely in the browser with ONNX Runtime Web; photos are never
uploaded.

Code, training pipeline and full results:
https://github.com/prachyabiswas/taranet-waste-recognition
"""


def _get(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "taranet-deploy"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()


def fetch_ort(version: str, dest: Path, ort_dir: str | None = None) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    if ort_dir:
        for f in ORT_FILES:
            shutil.copy2(Path(ort_dir) / f, dest / f)
        return
    meta = json.loads(_get(f"https://registry.npmjs.org/onnxruntime-web/{version}"))
    tarball, integrity = meta["dist"]["tarball"], meta["dist"]["integrity"]
    data = _get(tarball)
    algo, b64 = integrity.split("-", 1)
    if algo != "sha512" or base64.b64encode(hashlib.sha512(data).digest()).decode() != b64:
        raise SystemExit("onnxruntime-web download failed its integrity check; not publishing.")
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tf:
        for f in ORT_FILES:
            member = tf.getmember(f"package/dist/{f}")
            with tf.extractfile(member) as src, open(dest / f, "wb") as out:
                shutil.copyfileobj(src, out)


def build(web_dir: Path, out: Path, ort_version: str, ort_dir: str | None) -> None:
    model = web_dir / "model" / "model.onnx"
    if not model.exists():
        raise SystemExit(f"{model} not found. Run deploy/export_onnx.py first.")
    for f in PAGE_FILES:
        shutil.copy2(web_dir / f, out / f)
    shutil.copytree(web_dir / "model", out / "model")
    if (web_dir / "examples").exists():
        shutil.copytree(web_dir / "examples", out / "examples")
    fetch_ort(ort_version, out / "ort", ort_dir)
    (out / "README.md").write_text(SPACE_README, encoding="utf-8")


def static_url(space_id: str) -> str:
    owner, name = space_id.split("/")
    sub = f"{owner}-{name}".lower().replace("_", "-").replace(".", "-")
    return f"https://{sub}.static.hf.space"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--space-id", required=True, help="e.g. your-username/TaraNet")
    ap.add_argument("--web-dir", default=str(ROOT / "web"))
    ap.add_argument("--ort-version", default="1.31.1")
    ap.add_argument("--ort-dir", default=None, help="Use local onnxruntime-web dist files instead of downloading")
    ap.add_argument("--build-dir", default=None, help="Keep the built Space here (default: temporary)")
    ap.add_argument("--private", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="Build the Space folder but do not upload")
    args = ap.parse_args()

    tmp = None
    if args.build_dir:
        out = Path(args.build_dir)
        if out.exists():
            shutil.rmtree(out)
        out.mkdir(parents=True)
    else:
        tmp = tempfile.TemporaryDirectory()
        out = Path(tmp.name)
    build(Path(args.web_dir), out, args.ort_version, args.ort_dir)
    total = sum(p.stat().st_size for p in out.rglob("*") if p.is_file()) / 1e6
    print(f"built static Space in {out} ({total:.1f} MB)")
    if args.dry_run:
        return

    token = os.environ.get("HF_TOKEN")
    if not token:
        sys.exit("Set HF_TOKEN (a write token from huggingface.co/settings/tokens).")
    from huggingface_hub import HfApi
    api = HfApi(token=token)
    api.create_repo(args.space_id, repo_type="space", space_sdk="static", private=args.private, exist_ok=True)
    api.upload_folder(folder_path=str(out), repo_id=args.space_id, repo_type="space",
                      commit_message="Deploy TaraNet in-browser demo (ONNX Runtime Web)")
    print(f"Space page: https://huggingface.co/spaces/{args.space_id}")
    print(f"Direct app: {static_url(args.space_id)}")
    if tmp:
        tmp.cleanup()


if __name__ == "__main__":
    main()
