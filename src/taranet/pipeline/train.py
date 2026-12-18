"""Train TaraNet (or a baseline) on the prepared manifest.

    python scripts/train.py --config configs/taranet.yaml --data-dir work/data --run-dir runs/taranet

Writes ``best.pt`` (best validation macro-F1), ``last.pt``, ``history.json``,
``training_curves.png`` and the resolved ``config.yaml`` into the run dir.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from ..config import add_config_args, load_config, save_config
from ..data.dataset import OutlierDataset, PairedTrainDataset, balanced_sampler
from ..data.label_space import LabelSpace
from ..engine import cosine_schedule, infinite, make_loader, quick_val_metrics, train_one_epoch
from ..models import build_model
from ..plots import training_curves
from ..utils import count_params, ensure_dir, get_device, log, num_workers, save_json, set_seed
from .common import infer_df, read_manifest


def train(cfg, data_dir: str | Path, run_dir: str | Path, device_pref: str = "auto") -> dict:
    run_dir = ensure_dir(run_dir)
    save_config(cfg, run_dir / "config.yaml")
    set_seed(int(cfg.get("seed", 42)))
    device = get_device(device_pref)
    tc, lc = cfg["train"], cfg["loss"]

    manifest = read_manifest(data_dir)
    label_space = LabelSpace.build(manifest, cfg.get("label_space", "unified"))
    domains = sorted(manifest.loc[manifest["role"] == "train", "dataset"].unique().tolist())
    train_df = manifest[manifest["usage"] == "train"].reset_index(drop=True)
    val_df = manifest[manifest["usage"] == "val"].reset_index(drop=True)
    oe_df = manifest[manifest["usage"] == "oe"].reset_index(drop=True)
    log(f"device={device} | train={len(train_df)} val={len(val_df)} oe={len(oe_df)} | domains={domains} | "
        f"label space={label_space.mode} ({label_space.num_outputs} outputs)")

    workers = num_workers(tc.get("workers", -1))
    ds_train = PairedTrainDataset(train_df, label_space, domains, tc["img_size"],
                                  use_degradation=tc.get("use_degradation_aug", True),
                                  degradation_ops=tc.get("degradation_ops"), max_ops=tc.get("degradation_max_ops", 2),
                                  seed=int(cfg.get("seed", 42)))
    sampler = balanced_sampler(train_df, tc.get("sampler", "sqrt"), seed=int(cfg.get("seed", 42)))
    loader = make_loader(ds_train, tc["batch_size"], workers, shuffle=True, sampler=sampler, drop_last=True)
    oe_iter = None
    if tc.get("use_oe", True) and lc.get("w_oe", 0) > 0 and len(oe_df) > 0:
        oe_loader = make_loader(OutlierDataset(oe_df, tc["img_size"]), min(tc.get("oe_batch_size", 16), len(oe_df)),
                                max(0, workers // 2), shuffle=True, drop_last=True)
        oe_iter = infinite(oe_loader)
    elif tc.get("use_oe", True):
        log("No reserved unknown images available: outlier exposure disabled for this run.")

    model = build_model(cfg["model"], label_space.num_outputs, len(domains)).to(device)
    log(f"model={cfg['model'].get('type')} params={count_params(model) / 1e6:.1f}M")
    optimizer = torch.optim.AdamW(model.param_groups(tc["lr"], tc.get("backbone_lr_mult", 0.1),
                                                     tc.get("weight_decay", 0.05)))
    epochs = int(tc["epochs"])
    total = epochs * len(loader)
    scheduler = cosine_schedule(optimizer, int(tc.get("warmup_epochs", 1) * len(loader)), total)
    amp = bool(tc.get("amp", True)) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    matrix = label_space.matrix()

    history, best, bad_epochs = [], -1.0, 0
    patience = int(tc.get("early_stopping_patience", 5))
    for epoch in range(epochs):
        t0 = time.time()
        tr = train_one_epoch(model, loader, optimizer, scheduler, scaler, device, cfg, epoch, epochs, oe_iter,
                             amp=amp, log_every=int(tc.get("log_every", 50)), logger=log)
        val = quick_val_metrics(infer_df(model, val_df, label_space, cfg, device), matrix)
        row = {"epoch": epoch + 1, **tr, **val, "seconds": round(time.time() - t0, 1)}
        history.append(row)
        log(f"epoch {epoch + 1}/{epochs} loss {tr['loss']:.4f} train_acc {tr['train_acc']:.3f} | "
            f"val_acc {val['val_acc']:.3f} val_F1 {val['val_macro_f1']:.3f} val_nll {val['val_nll']:.3f} "
            f"({row['seconds']}s)")
        ckpt = {"model_state": model.state_dict(), "model_cfg": dict(cfg["model"]), "label_space": label_space.to_dict(),
                "domains": domains, "img_size": tc["img_size"], "epoch": epoch + 1, "val": val, "config": cfg.to_dict()}
        torch.save(ckpt, run_dir / "last.pt")
        if val["val_macro_f1"] > best:
            best, bad_epochs = val["val_macro_f1"], 0
            torch.save(ckpt, run_dir / "best.pt")
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                log(f"early stopping: no val macro-F1 improvement for {patience} epochs")
                break
        save_json(history, run_dir / "history.json")
    training_curves(history, run_dir / "training_curves.png")
    summary = {"best_val_macro_f1": best, "epochs_run": len(history), "params": count_params(model),
               "train_seconds": float(np.sum([h["seconds"] for h in history]))}
    save_json(summary, run_dir / "train_summary.json")
    return summary


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(ap)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args(argv)
    train(load_config(args.config, args.overrides), args.data_dir, args.run_dir, args.device)


if __name__ == "__main__":
    main()
