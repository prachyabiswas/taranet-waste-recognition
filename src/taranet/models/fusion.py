"""Adaptive Material-Semantic Cross-Attention (proposal Step 7).

Instead of concatenating F_s and F_m, the two token sets exchange
information in both directions:

* semantic tokens query material tokens ("which surface evidence supports
  this shape?"),
* material tokens query semantic tokens ("which object does this texture
  belong to?").

The pooled results are combined with a learned, per-sample, per-channel
gate g:  F_fused = g * m + (1 - g) * s. The mean of g is returned as the
sample's *material reliance*, which makes the fusion inspectable: e.g. the
model should lean on material cues for glass vs plastic and on shape for
cardboard vs paper.
"""

from __future__ import annotations

import torch
import torch.nn as nn


def sincos_2d(h: int, w: int, dim: int, device, dtype) -> torch.Tensor:
    """Fixed 2D sine-cosine position embedding, shape (h*w, dim)."""
    quarter = dim // 4
    omega = 1.0 / (10000 ** (torch.arange(quarter, device=device, dtype=torch.float32) / max(quarter, 1)))
    ys, xs = torch.meshgrid(torch.arange(h, device=device, dtype=torch.float32),
                            torch.arange(w, device=device, dtype=torch.float32), indexing="ij")
    out_y = ys.flatten()[:, None] * omega[None]
    out_x = xs.flatten()[:, None] * omega[None]
    emb = torch.cat([out_x.sin(), out_x.cos(), out_y.sin(), out_y.cos()], dim=1)
    if emb.shape[1] < dim:
        emb = torch.cat([emb, torch.zeros(emb.shape[0], dim - emb.shape[1], device=device)], dim=1)
    return emb.to(dtype)


def to_tokens(fmap: torch.Tensor) -> torch.Tensor:
    b, c, h, w = fmap.shape
    tokens = fmap.flatten(2).transpose(1, 2)
    return tokens + sincos_2d(h, w, c, fmap.device, fmap.dtype)[None]


class FeedForward(nn.Module):
    def __init__(self, dim: int, ratio: float = 2.0, drop: float = 0.0):
        super().__init__()
        hidden = int(dim * ratio)
        self.net = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(drop),
                                 nn.Linear(hidden, dim), nn.Dropout(drop))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class BidirectionalCrossAttention(nn.Module):
    def __init__(self, dim: int, heads: int, drop: float = 0.0):
        super().__init__()
        self.norm_s, self.norm_m = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.s_from_m = nn.MultiheadAttention(dim, heads, dropout=drop, batch_first=True)
        self.m_from_s = nn.MultiheadAttention(dim, heads, dropout=drop, batch_first=True)
        self.ff_s, self.ff_m = FeedForward(dim, drop=drop), FeedForward(dim, drop=drop)

    def forward(self, s: torch.Tensor, m: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        sn, mn = self.norm_s(s), self.norm_m(m)
        s = s + self.s_from_m(sn, mn, mn, need_weights=False)[0]
        m = m + self.m_from_s(mn, sn, sn, need_weights=False)[0]
        return s + self.ff_s(s), m + self.ff_m(m)


class AdaptiveCrossAttentionFusion(nn.Module):
    def __init__(self, dim: int, heads: int = 8, depth: int = 1, drop: float = 0.0):
        super().__init__()
        self.blocks = nn.ModuleList([BidirectionalCrossAttention(dim, heads, drop) for _ in range(depth)])
        self.norm_s, self.norm_m = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.gate = nn.Sequential(nn.Linear(2 * dim, dim), nn.GELU(), nn.Linear(dim, dim))
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.zeros_(self.gate[-1].bias)  # start at g = 0.5: equal trust in both branches
        self.out_norm = nn.LayerNorm(dim)

    def forward(self, s_map: torch.Tensor, m_map: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        s, m = to_tokens(s_map), to_tokens(m_map)
        for blk in self.blocks:
            s, m = blk(s, m)
        s_vec, m_vec = self.norm_s(s).mean(1), self.norm_m(m).mean(1)
        g = torch.sigmoid(self.gate(torch.cat([s_vec, m_vec], dim=1)))
        fused = self.out_norm(g * m_vec + (1 - g) * s_vec)
        return fused, g.mean(dim=1)


class ConcatFusion(nn.Module):
    """Ablation: plain concatenation + projection instead of cross-attention."""

    def __init__(self, dim: int):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(2 * dim, dim), nn.GELU(), nn.Linear(dim, dim))
        self.out_norm = nn.LayerNorm(dim)

    def forward(self, s_map: torch.Tensor, m_map: torch.Tensor) -> tuple[torch.Tensor, None]:
        s_vec, m_vec = s_map.mean((2, 3)), m_map.mean((2, 3))
        return self.out_norm(self.proj(torch.cat([s_vec, m_vec], dim=1))), None


class SingleBranchPool(nn.Module):
    """Ablation: only one branch, global average pooling."""

    def __init__(self, dim: int):
        super().__init__()
        self.out_norm = nn.LayerNorm(dim)

    def forward(self, fmap: torch.Tensor) -> torch.Tensor:
        return self.out_norm(fmap.mean((2, 3)))
