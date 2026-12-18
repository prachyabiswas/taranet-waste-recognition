"""Heads: known-waste classifier (Step 9) and GRL domain head (Step 4 / Step 7)."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class GradientReversal(torch.autograd.Function):
    """Identity forward; multiplies the gradient by -lambda backward (Ganin & Lempitsky, 2015)."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, lambd: float) -> torch.Tensor:
        ctx.lambd = lambd
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        return -ctx.lambd * grad, None


def grad_reverse(x: torch.Tensor, lambd: float) -> torch.Tensor:
    return GradientReversal.apply(x, lambd)


class DomainHead(nn.Module):
    """Predicts which source dataset a feature came from. Through the GRL the
    backbone is pushed to make this impossible, i.e. dataset-invariant."""

    def __init__(self, dim: int, num_domains: int, drop: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim, dim // 2), nn.GELU(), nn.Dropout(drop), nn.Linear(dim // 2, num_domains))

    def forward(self, feats: torch.Tensor, lambd: float) -> torch.Tensor:
        return self.net(grad_reverse(feats, lambd))


class CosineClassifier(nn.Module):
    """logits = s * cos(f, w_k). Normalised features give a clean angular
    feature space, which the prototype-based open-set score relies on."""

    def __init__(self, dim: int, num_classes: int, init_scale: float = 16.0, max_scale: float = 64.0):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(num_classes, dim) * 0.02)
        self.log_scale = nn.Parameter(torch.tensor(math.log(init_scale)))
        self.max_log_scale = math.log(max_scale)

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        scale = self.log_scale.clamp(max=self.max_log_scale).exp()
        return scale * F.normalize(feats, dim=1) @ F.normalize(self.weight, dim=1).t()
