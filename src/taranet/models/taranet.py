"""TaraNet and the baseline classifiers it is compared against.

Forward pass of TaraNet for one image x::

    F_s = SemanticBranch(x)                  # shape / structure / context (Step 6)
    F_m = MaterialBranch(x)                  # texture / edges / surface   (Step 6)
    F_fused, g = CrossAttentionFusion(F_s, F_m)                            (Step 7)
    logits   = CosineClassifier(F_fused)     # known waste classes         (Step 9)
    domain   = DomainHead(GRL(F_fused))      # adversarial, training only  (Step 4/7)

Clean and degraded views are passed as one concatenated batch during
training; the consistency loss between their F_fused (Step 8) lives in
``taranet.losses``. Open-set scoring, temperature scaling and selective
prediction (Steps 10-13) operate on the outputs of a trained model and
live in ``taranet.calibration``.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .branches import MaterialBranch, SemanticBranch, create_backbone
from .fusion import AdaptiveCrossAttentionFusion, ConcatFusion, SingleBranchPool
from .heads import CosineClassifier, DomainHead


class TaraNet(nn.Module):
    def __init__(self, cfg: dict, num_outputs: int, num_domains: int):
        super().__init__()
        self.cfg = dict(cfg)
        dim = cfg.get("dim", 384)
        self.use_semantic = cfg.get("use_semantic", True)
        self.use_material = cfg.get("use_material", True)
        if not (self.use_semantic or self.use_material):
            raise ValueError("At least one of use_semantic / use_material must be true")
        pretrained = cfg.get("pretrained", True)
        self.semantic = SemanticBranch(cfg["semantic_backbone"], pretrained, dim) if self.use_semantic else None
        self.material = (MaterialBranch(cfg["material_backbone"], pretrained, dim, cfg.get("use_texture_stem", True))
                         if self.use_material else None)
        if self.use_semantic and self.use_material:
            if cfg.get("fusion", "cross_attention") == "cross_attention":
                self.fusion = AdaptiveCrossAttentionFusion(dim, cfg.get("heads", 8), cfg.get("fusion_depth", 1),
                                                           cfg.get("dropout", 0.1))
            else:
                self.fusion = ConcatFusion(dim)
        else:
            self.fusion = SingleBranchPool(dim)
        self.dropout = nn.Dropout(cfg.get("dropout", 0.1))
        self.classifier = CosineClassifier(dim, num_outputs, cfg.get("init_scale", 16.0))
        self.domain_head = DomainHead(dim, num_domains) if cfg.get("use_grl", True) and num_domains > 1 else None
        self.feature_dim = dim

    def forward(self, x: torch.Tensor, grl_lambda: float = 0.0) -> dict:
        s = self.semantic(x) if self.semantic is not None else None
        m = self.material(x) if self.material is not None else None
        gate = None
        if s is not None and m is not None:
            fused, gate = self.fusion(s, m)
        else:
            fused = self.fusion(s if s is not None else m)
        logits = self.classifier(self.dropout(fused))
        out = {"logits": logits, "features": fused}
        if gate is not None:
            out["gate"] = gate
        if self.domain_head is not None and self.training:
            out["domain_logits"] = self.domain_head(fused, grl_lambda)
        return out

    def param_groups(self, lr: float, backbone_lr_mult: float, weight_decay: float) -> list[dict]:
        backbone, other = [], []
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            (backbone if ".backbone." in f".{name}" else other).append(p)
        return [{"params": backbone, "lr": lr * backbone_lr_mult, "weight_decay": weight_decay},
                {"params": other, "lr": lr, "weight_decay": weight_decay}]

    def cam_layers(self) -> dict[str, nn.Module]:
        layers = {}
        if self.semantic is not None:
            layers["semantic"] = self.semantic.proj
        if self.material is not None:
            layers["material"] = self.material.fuse
        return layers


class BaselineClassifier(nn.Module):
    """A single timm backbone with its standard linear head (the comparison baselines)."""

    def __init__(self, cfg: dict, num_outputs: int, num_domains: int = 0):
        super().__init__()
        self.cfg = dict(cfg)
        self.net = create_backbone(cfg["backbone"], cfg.get("pretrained", True), num_classes=num_outputs,
                                   drop_rate=cfg.get("dropout", 0.0))
        self.feature_dim = self.net.num_features

    def forward(self, x: torch.Tensor, grl_lambda: float = 0.0) -> dict:
        ff = self.net.forward_features(x)
        feats = self.net.forward_head(ff, pre_logits=True)
        logits = self.net.forward_head(ff)
        return {"logits": logits, "features": feats}

    def param_groups(self, lr: float, backbone_lr_mult: float, weight_decay: float) -> list[dict]:
        head_ids = {id(p) for p in self.net.get_classifier().parameters()}
        head = [p for p in self.parameters() if id(p) in head_ids]
        body = [p for p in self.parameters() if id(p) not in head_ids]
        return [{"params": body, "lr": lr * backbone_lr_mult, "weight_decay": weight_decay},
                {"params": head, "lr": lr, "weight_decay": weight_decay}]

    def cam_layers(self) -> dict[str, nn.Module]:
        return {}


def build_model(model_cfg: dict, num_outputs: int, num_domains: int) -> nn.Module:
    kind = model_cfg.get("type", "taranet")
    if kind == "taranet":
        return TaraNet(model_cfg, num_outputs, num_domains)
    if kind == "baseline":
        return BaselineClassifier(model_cfg, num_outputs, num_domains)
    raise ValueError(f"Unknown model type {kind!r}")
