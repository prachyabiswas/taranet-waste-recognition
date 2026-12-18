"""Training and inference loops."""

from __future__ import annotations

import math
from contextlib import nullcontext

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .losses import consistency_loss, dann_lambda, outlier_exposure_loss


def autocast_ctx(device: torch.device, enabled: bool):
    if enabled and device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    return nullcontext()


def make_loader(ds, batch_size: int, workers: int, shuffle: bool = False, sampler=None, drop_last: bool = False):
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle and sampler is None, sampler=sampler,
                      num_workers=workers, pin_memory=torch.cuda.is_available(), drop_last=drop_last,
                      persistent_workers=workers > 0)


def cosine_schedule(optimizer, warmup_steps: int, total_steps: int):
    def fn(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, fn)


def infinite(loader):
    while True:
        for batch in loader:
            yield batch


def train_one_epoch(model, loader, optimizer, scheduler, scaler, device, cfg: dict, epoch: int,
                    total_epochs: int, oe_iter=None, amp: bool = True, log_every: int = 50, logger=print) -> dict:
    model.train()
    lc = cfg["loss"]
    paired = cfg["train"].get("use_degradation_aug", True) and (lc.get("w_deg", 0) > 0 or lc.get("w_cons", 0) > 0)
    steps = len(loader)
    totals: dict[str, float] = {}
    correct = seen = 0
    for step, batch in enumerate(loader):
        progress = (epoch + step / max(1, steps)) / max(1, total_epochs)
        lam = dann_lambda(progress, lc.get("grl_max_lambda", 1.0))
        clean = batch["image"].to(device, non_blocking=True)
        y = batch["target"].to(device, non_blocking=True)
        d = batch["domain"].to(device, non_blocking=True)
        n = clean.size(0)
        parts = [clean]
        if paired:
            parts.append(batch["image_deg"].to(device, non_blocking=True))
        n_oe = 0
        if oe_iter is not None and lc.get("w_oe", 0) > 0:
            x_oe = next(oe_iter)["image"].to(device, non_blocking=True)
            parts.append(x_oe)
            n_oe = x_oe.size(0)
        x = torch.cat(parts) if len(parts) > 1 else clean

        with autocast_ctx(device, amp):
            out = model(x, grl_lambda=lam)
            logits, feats = out["logits"].float(), out["features"].float()
            loss_ce = F.cross_entropy(logits[:n], y, label_smoothing=lc.get("label_smoothing", 0.0))
            loss = loss_ce
            logs = {"ce": loss_ce.item()}
            if paired:
                loss_deg = F.cross_entropy(logits[n:2 * n], y, label_smoothing=lc.get("label_smoothing", 0.0))
                loss_cons = consistency_loss(feats[:n], feats[n:2 * n], lc.get("stop_grad_clean", True))
                loss = loss + lc.get("w_deg", 0.5) * loss_deg + lc.get("w_cons", 1.0) * loss_cons
                logs.update(ce_deg=loss_deg.item(), cons=loss_cons.item())
            if "domain_logits" in out and lc.get("w_dom", 0) > 0:
                k = 2 * n if paired else n
                dom_logits = out["domain_logits"][:k].float()
                dom_y = d.repeat(2) if paired else d
                valid = dom_y >= 0
                if valid.any():
                    loss_dom = F.cross_entropy(dom_logits[valid], dom_y[valid])
                    loss = loss + lc["w_dom"] * loss_dom
                    logs["dom"] = loss_dom.item()
                    logs["dom_acc"] = (dom_logits[valid].argmax(1) == dom_y[valid]).float().mean().item()
            if n_oe:
                loss_oe = outlier_exposure_loss(logits[-n_oe:])
                loss = loss + lc["w_oe"] * loss_oe
                logs["oe"] = loss_oe.item()

        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["train"].get("grad_clip", 1.0))
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        logs["loss"] = loss.item()
        for k, v in logs.items():
            totals[k] = totals.get(k, 0.0) + v
        correct += (logits[:n].argmax(1) == y).sum().item()
        seen += n
        if log_every and (step + 1) % log_every == 0:
            logger(f"  epoch {epoch + 1} step {step + 1}/{steps} loss {loss.item():.4f} grl_lambda {lam:.2f}")
    result = {k: v / max(1, steps) for k, v in totals.items()}
    result["train_acc"] = correct / max(1, seen)
    result["lr"] = scheduler.get_last_lr()[-1]
    return result


@torch.no_grad()
def run_inference(model, loader, device, amp: bool = True) -> dict:
    model.eval()
    logits, feats, gates, targets, coarse = [], [], [], [], []
    for batch in loader:
        x = batch["image"].to(device, non_blocking=True)
        with autocast_ctx(device, amp):
            out = model(x)
        logits.append(out["logits"].float().cpu())
        feats.append(out["features"].float().cpu())
        gates.append(out["gate"].float().cpu() if "gate" in out else torch.full((x.size(0),), float("nan")))
        targets.append(batch["target"])
        coarse.append(batch["coarse"])
    return {"logits": torch.cat(logits).numpy(), "features": torch.cat(feats).numpy(),
            "gate": torch.cat(gates).numpy(), "target": torch.cat(targets).numpy(),
            "coarse": torch.cat(coarse).numpy()}


def quick_val_metrics(res: dict, matrix: np.ndarray) -> dict:
    from .metrics import classification_metrics, softmax
    probs = softmax(res["logits"], 1.0) @ matrix
    pred = probs.argmax(1)
    y = res["coarse"]
    m = classification_metrics(y, pred, [str(i) for i in range(matrix.shape[1])])
    nll = float(-np.mean(np.log(np.clip(probs[np.arange(len(y)), y], 1e-12, 1.0))))
    return {"val_acc": m["accuracy"], "val_macro_f1": m["macro_f1"], "val_nll": nll}
