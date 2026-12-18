"""Helpers shared by train / calibrate / evaluate: manifests, checkpoints, loaders."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import torch

from ..calibration import Calibrator
from ..data.dataset import EvalDataset
from ..data.label_space import LabelSpace
from ..engine import make_loader, run_inference
from ..models import build_model
from ..utils import load_json, num_workers


def read_manifest(data_dir: str | Path) -> pd.DataFrame:
    df = pd.read_csv(Path(data_dir) / "manifest.csv", keep_default_na=False)
    df["source_label_norm"] = df["source_label_norm"].astype(str)
    df["unknown_family_seen_in_oe"] = df["unknown_family_seen_in_oe"].astype(str).str.lower().eq("true")
    return df


def load_checkpoint(run_dir: str | Path, device, which: str = "best.pt"):
    ckpt = torch.load(Path(run_dir) / which, map_location="cpu", weights_only=False)
    label_space = LabelSpace.from_dict(ckpt["label_space"])
    model_cfg = dict(ckpt["model_cfg"], pretrained=False)  # weights come from the checkpoint
    model = build_model(model_cfg, label_space.num_outputs, len(ckpt["domains"]))
    model.load_state_dict(ckpt["model_state"])
    model.to(device).eval()
    return model, label_space, ckpt


def load_calibrator(run_dir: str | Path) -> Calibrator:
    return Calibrator.from_dict(load_json(Path(run_dir) / "calibration.json"))


def infer_df(model, df: pd.DataFrame, label_space: LabelSpace, cfg, device, degradation: str | None = None,
             severity: int = 3) -> dict:
    if len(df) == 0:
        return {}
    ds = EvalDataset(df, label_space, cfg["train"]["img_size"], degradation=degradation, severity=severity)
    loader = make_loader(ds, cfg["train"].get("eval_batch_size", cfg["train"]["batch_size"] * 2),
                         num_workers(cfg["train"].get("workers", -1)))
    return run_inference(model, loader, device, amp=cfg["train"].get("amp", True))
