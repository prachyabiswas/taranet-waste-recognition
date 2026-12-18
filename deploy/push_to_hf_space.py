"""Deploy the app to a Hugging Face Space (free CPU hosting, public URL).

    export HF_TOKEN=hf_...            # a *write* token from huggingface.co/settings/tokens
    python deploy/push_to_hf_space.py --space-id <hf-username>/TaraNet

Builds a self-contained Space folder (app.py, the `taranet` package, the
exported artifacts and example images, requirements, Space card) and
uploads it. Run scripts/export_artifacts.py first. The token is read from
the environment (or a Kaggle secret), never written to disk or logs.
"""

from __future__ import annotations

import argparse
import os
import shutil
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

SPACE_CARD = """---
title: TaraNet Waste Recognition
colorFrom: green
colorTo: blue
sdk: gradio
sdk_version: {gradio_version}
app_file: app.py
pinned: true
license: mit
short_description: Waste classification that knows when it does not know
---

# TaraNet: trustworthy waste recognition

Upload a photo of a waste item. TaraNet predicts its material (plastic, paper, glass, metal,
organic, other) and decides whether the prediction is safe to act on automatically:

* **ACCEPT**: known material, calibrated confidence above the validated threshold
* **REVIEW**: plausible but uncertain, send to a human
* **REJECT**: looks like none of the known classes (battery, electronics, textile, footwear)
  or the model is more likely wrong than right

Code, training pipeline and full evaluation: {repo}
"""


def build(staging: Path, gradio_version: str, repo: str) -> None:
    artifacts = ROOT / "app" / "artifacts"
    if not (artifacts / "model.pt").exists():
        raise SystemExit("app/artifacts/model.pt not found: run scripts/export_artifacts.py first")
    shutil.copy(ROOT / "app" / "app.py", staging / "app.py")
    shutil.copy(ROOT / "app" / "requirements.txt", staging / "requirements.txt")
    shutil.copytree(ROOT / "src" / "taranet", staging / "taranet",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "pipeline"))
    shutil.copytree(artifacts, staging / "artifacts")
    if (ROOT / "app" / "examples").exists():
        shutil.copytree(ROOT / "app" / "examples", staging / "examples")
    (staging / "README.md").write_text(SPACE_CARD.format(gradio_version=gradio_version, repo=repo), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--space-id", required=True, help="<hf-username>/<space-name>")
    ap.add_argument("--token", default=None, help="Defaults to the HF_TOKEN environment variable")
    ap.add_argument("--private", action="store_true")
    ap.add_argument("--gradio-version", default=None, help="Defaults to the locally installed Gradio version")
    ap.add_argument("--repo", default="https://github.com/prachyabiswas/taranet-waste-recognition")
    ap.add_argument("--dry-run", action="store_true", help="Only build the Space folder and print its path")
    args = ap.parse_args()

    if args.gradio_version is None:
        import gradio
        args.gradio_version = gradio.__version__
    staging = Path(tempfile.mkdtemp(prefix="taranet_space_"))
    build(staging, args.gradio_version, args.repo)
    files = sorted(str(p.relative_to(staging)) for p in staging.rglob("*") if p.is_file())
    print(f"Space folder built at {staging} ({len(files)} files)")
    if args.dry_run:
        return

    from huggingface_hub import HfApi
    token = args.token or os.environ.get("HF_TOKEN")
    if not token:
        raise SystemExit("No token: set HF_TOKEN (write access) or pass --token")
    api = HfApi(token=token)
    api.create_repo(args.space_id, repo_type="space", space_sdk="gradio", private=args.private, exist_ok=True)
    api.upload_folder(folder_path=str(staging), repo_id=args.space_id, repo_type="space",
                      commit_message="Deploy TaraNet app")
    print(f"Deployed: https://huggingface.co/spaces/{args.space_id}")


if __name__ == "__main__":
    main()
