import pytest
import torch

from taranet.losses import consistency_loss, dann_lambda, outlier_exposure_loss
from taranet.models import build_model
from taranet.models.heads import grad_reverse

BASE = dict(type="taranet", semantic_backbone="resnet18", material_backbone="resnet18", pretrained=False,
            dim=32, heads=4)


@pytest.mark.parametrize("variant", [
    {}, {"fusion": "concat"}, {"use_material": False}, {"use_semantic": False}, {"use_texture_stem": False},
    {"use_grl": False},
])
def test_taranet_variants_forward_backward(variant):
    model = build_model({**BASE, **variant}, num_outputs=6, num_domains=3).train()
    out = model(torch.randn(4, 3, 64, 64), grl_lambda=0.5)
    assert out["logits"].shape == (4, 6) and out["features"].shape == (4, 32)
    assert ("domain_logits" in out) == variant.get("use_grl", True)
    out["logits"].sum().backward()
    model.eval()
    assert "domain_logits" not in model(torch.randn(2, 3, 64, 64))


def test_baseline_forward():
    model = build_model({"type": "baseline", "backbone": "resnet18", "pretrained": False}, 6, 0)
    out = model(torch.randn(2, 3, 64, 64))
    assert out["logits"].shape == (2, 6) and out["features"].ndim == 2


def test_gradient_reversal_flips_sign():
    x = torch.ones(3, requires_grad=True)
    grad_reverse(x, 0.7).sum().backward()
    assert torch.allclose(x.grad, torch.full((3,), -0.7))


def test_losses():
    f = torch.randn(4, 8)
    assert consistency_loss(f, f).abs() < 1e-6
    assert abs(outlier_exposure_loss(torch.zeros(2, 5)).item() - torch.log(torch.tensor(5.0)).item()) < 1e-6
    assert dann_lambda(0.0) == 0.0 and 0.99 < dann_lambda(1.0) <= 1.0
