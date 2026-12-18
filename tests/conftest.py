import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return ROOT


@pytest.fixture(scope="session")
def mock_prepared(tmp_path_factory):
    """Mock datasets -> prepared manifest, shared by the end-to-end tests."""
    from taranet.config import load_config
    from taranet.mock import make_mock_datasets
    from taranet.pipeline.prepare import prepare

    base = tmp_path_factory.mktemp("e2e")
    mock_root = make_mock_datasets(base / "mock_data", per_class=16, size=80, taco_photos=60)
    cfg = load_config([ROOT / "configs" / "data_mock.yaml"])
    for name in cfg["datasets"]:
        cfg["datasets"][name]["root"] = str(mock_root / name)
    out = base / "prepared"
    df, report = prepare(cfg, out, workers=1)
    return {"base": base, "data_dir": out, "manifest": df, "report": report}
