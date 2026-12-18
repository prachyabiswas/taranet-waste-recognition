"""Training objectives.

L = CE(clean) + w_deg * CE(degraded)                     known classes   (Step 9, Step 5)
  + w_cons * consistency(F_fused^c, F_fused^d)           robustness      (Step 8)
  + w_dom  * CE(domain head through GRL)                 domain adapt.   (Step 4 / 7)
  + w_oe   * outlier-exposure loss on reserved unknowns  unknown sim.    (Step 11)
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def consistency_loss(f_clean: torch.Tensor, f_deg: torch.Tensor, stop_grad_clean: bool = True) -> torch.Tensor:
    """1 - cos(F_fused^c, F_fused^d), computed on fused features (not on pixels).

    The clean view is the anchor (stop-gradient): degraded features are
    pulled toward clean ones, never the other way round, so the clean
    representation does not lose information to accommodate bad images.
    """
    anchor = f_clean.detach() if stop_grad_clean else f_clean
    return (1.0 - F.cosine_similarity(anchor, f_deg, dim=1)).mean()


def outlier_exposure_loss(logits: torch.Tensor) -> torch.Tensor:
    """Cross-entropy to the uniform distribution (Hendrycks et al., 2019):
    on out-of-taxonomy images the model should not favour any known class."""
    return -F.log_softmax(logits.float(), dim=1).mean(dim=1).mean()


def dann_lambda(progress: float, max_lambda: float = 1.0, gamma: float = 10.0) -> float:
    """GRL strength ramp from Ganin & Lempitsky (2015): 0 at the start, -> max_lambda."""
    progress = min(max(progress, 0.0), 1.0)
    return max_lambda * (2.0 / (1.0 + math.exp(-gamma * progress)) - 1.0)
