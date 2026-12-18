"""Dual feature extraction (proposal Step 6).

* ``SemanticBranch``: a deep pretrained backbone (default ConvNeXt-Tiny)
  whose last stage sees the whole object, giving shape, structure and
  context. Output: a stride-32 token map F_s.
* ``MaterialBranch``: deliberately *shallow* and high resolution. It keeps
  only the early stages of a CNN (strides 4 and 8, where filters respond to
  edges, gloss and surface texture rather than object identity) and adds a
  fixed bank of oriented Gabor filters at 0/45/90/135 degrees, in the
  spirit of the directional texture descriptor of Al-Shamasneh et al.
  (2026). Output: a stride-16 token map F_m.

The two branches share no weights and run in parallel: plastic and glass
bottles have the same *shape* but different *surface*, which is exactly
the case the material branch is there for.
"""

from __future__ import annotations

import math

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..data.dataset import IMAGENET_MEAN, IMAGENET_STD


def create_backbone(name: str, pretrained: bool, **kwargs) -> nn.Module:
    try:
        return timm.create_model(name, pretrained=pretrained, **kwargs)
    except Exception as exc:  # most often: no internet access for pretrained weights
        if pretrained:
            raise RuntimeError(
                f"Could not create pretrained backbone {name!r}. Pretrained weights are downloaded from the "
                "Hugging Face Hub; on Kaggle enable 'Internet' in the notebook settings. "
                f"Original error: {exc}") from exc
        raise


def to_nchw(feat: torch.Tensor, channels: int) -> torch.Tensor:
    """timm returns NHWC maps for some models (e.g. Swin)."""
    if feat.ndim == 4 and feat.shape[1] != channels and feat.shape[-1] == channels:
        return feat.permute(0, 3, 1, 2).contiguous()
    return feat


def conv_bn_act(cin: int, cout: int, k: int = 3, s: int = 1) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(cin, cout, k, s, k // 2, bias=False), nn.BatchNorm2d(cout), nn.GELU())


class SemanticBranch(nn.Module):
    def __init__(self, backbone: str, pretrained: bool, dim: int):
        super().__init__()
        probe = create_backbone(backbone, False, features_only=True)
        last = len(probe.feature_info.channels()) - 1
        del probe
        self.backbone = create_backbone(backbone, pretrained, features_only=True, out_indices=(last,))
        self.in_channels = self.backbone.feature_info.channels()[-1]
        self.proj = conv_bn_act(self.in_channels, dim, k=1)
        self.out_channels = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = to_nchw(self.backbone(x)[-1], self.in_channels)
        return self.proj(feat)


class DirectionalTextureStem(nn.Module):
    """Fixed quadrature Gabor filters (4 orientations x 2 scales) + learnable layers, stride 8."""

    def __init__(self, out_channels: int = 64, orientations=(0, 45, 90, 135), sigmas=(1.0, 2.0), ksize: int = 9):
        super().__init__()
        kernels = []
        half = ksize // 2
        yy, xx = torch.meshgrid(torch.arange(-half, half + 1.0), torch.arange(-half, half + 1.0), indexing="ij")
        for sigma in sigmas:
            lam = 4.0 * sigma
            for deg in orientations:
                th = math.radians(deg)
                xr = xx * math.cos(th) + yy * math.sin(th)
                yr = -xx * math.sin(th) + yy * math.cos(th)
                env = torch.exp(-(xr ** 2 + (0.5 * yr) ** 2) / (2 * sigma ** 2))
                even = env * torch.cos(2 * math.pi * xr / lam)
                odd = env * torch.sin(2 * math.pi * xr / lam)
                even = even - even.mean()
                kernels += [even / even.abs().sum(), odd / odd.abs().sum()]
        self.register_buffer("bank", torch.stack(kernels).unsqueeze(1), persistent=False)
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("lum", torch.tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1), persistent=False)
        n = len(kernels) // 2
        self.learn = nn.Sequential(conv_bn_act(n, 32, s=2), conv_bn_act(32, 64, s=2), conv_bn_act(64, out_channels, s=2))
        self.out_channels = out_channels

    def responses(self, x: torch.Tensor) -> torch.Tensor:
        rgb = x * self.std + self.mean
        gray = (rgb * self.lum).sum(1, keepdim=True)
        resp = F.conv2d(gray, self.bank.to(gray.dtype), padding=self.bank.shape[-1] // 2)
        even, odd = resp[:, 0::2], resp[:, 1::2]
        return torch.log1p(20.0 * torch.sqrt(even ** 2 + odd ** 2 + 1e-8))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.learn(self.responses(x))


class MaterialBranch(nn.Module):
    def __init__(self, backbone: str, pretrained: bool, dim: int, use_texture_stem: bool = True):
        super().__init__()
        probe = create_backbone(backbone, False, features_only=True)
        reductions = probe.feature_info.reduction()
        del probe
        idx4 = min(range(len(reductions)), key=lambda i: (abs(reductions[i] - 4), i))
        idx8 = min(range(len(reductions)), key=lambda i: (abs(reductions[i] - 8), i))
        self.backbone = create_backbone(backbone, pretrained, features_only=True, out_indices=(idx4, idx8))
        c4, c8 = self.backbone.feature_info.channels()
        self.c4, self.c8 = c4, c8
        self.texture = DirectionalTextureStem(64) if use_texture_stem else None
        cin = c4 + c8 + (64 if use_texture_stem else 0)
        self.fuse = nn.Sequential(conv_bn_act(cin, dim, k=1), conv_bn_act(dim, dim, k=3, s=2))
        self.out_channels = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f4, f8 = self.backbone(x)
        f4, f8 = to_nchw(f4, self.c4), to_nchw(f8, self.c8)
        # Python ints keep the pooling size static, so the graph exports to ONNX
        # (the deployed model runs at a fixed input size). Values are unchanged.
        size = (int(f8.shape[-2]), int(f8.shape[-1]))
        parts = [F.adaptive_avg_pool2d(f4, size), f8]
        if self.texture is not None:
            t = self.texture(x)
            same = (int(t.shape[-2]), int(t.shape[-1])) == size
            parts.append(t if same else F.adaptive_avg_pool2d(t, size))
        return self.fuse(torch.cat(parts, dim=1))
