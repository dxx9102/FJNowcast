import sys
import types

import pytest
import torch
from torch import nn

from fjnowcast.losses.balanced import BalancedL1EMA
from fjnowcast.losses.composite import LossWeights, NowcastLoss
from fjnowcast.losses.perceptual import load_frozen_lpips, lpips_style_loss


class TinyFeatures(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layer = nn.Conv2d(3, 4, 3, padding=1, bias=False)
        for parameter in self.parameters():
            parameter.requires_grad_(False)

    def forward(self, values: torch.Tensor) -> tuple[torch.Tensor]:
        return (self.layer(values),)


class PairwiseFeatures(nn.Module):
    pairwise = True

    def forward(self, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return (prediction - target).square().mean(dim=1, keepdim=True)


def _inputs() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    prediction = torch.rand(2, 1, 8, 16, 16, requires_grad=True)
    target = torch.rand_like(prediction)
    tp_class = torch.randint(0, 11, (2, 16, 16), dtype=torch.int64)
    logits = torch.randn(2, 11, 16, 16, requires_grad=True)
    mask = torch.ones(2, 1, 8, 16, 16, dtype=torch.bool)
    mask[:, :, :, 0] = False
    return prediction, target, tp_class, logits, mask


def test_all_losses_are_finite_and_differentiable() -> None:
    prediction, target, tp_class, logits, mask = _inputs()
    criterion = NowcastLoss(LossWeights(lpips=0.1), feature_extractor=TinyFeatures())
    values = criterion(prediction, target, logits, tp_class, mask)
    assert set(values) == {"charbonnier", "balanced_l1", "lpips", "ssim", "focal", "dice", "total"}
    assert all(torch.isfinite(value) for value in values.values())
    values["total"].backward()
    assert prediction.grad is not None and logits.grad is not None


def test_balanced_state_updates_and_is_checkpointable() -> None:
    state = BalancedL1EMA()
    state.update(torch.zeros(2, 4, 4, dtype=torch.int64))
    assert state.frequencies[0] > 0
    clone = BalancedL1EMA()
    clone.load_state_dict(state.state_dict())
    assert torch.equal(clone.frequencies, state.frequencies)


def test_missing_lpips_features_is_explicit() -> None:
    with pytest.raises(RuntimeError, match="feature extractor"):
        NowcastLoss(LossWeights(lpips=0.1))


def test_lpips_accepts_injected_features() -> None:
    prediction, target, _, _, mask = _inputs()
    value = lpips_style_loss(prediction, target, mask, feature_extractor=TinyFeatures())
    assert torch.isfinite(value)


def test_lpips_accepts_pairwise_backend_contract() -> None:
    prediction, target, _, _, mask = _inputs()
    value = lpips_style_loss(prediction, target, mask, feature_extractor=PairwiseFeatures())
    assert torch.isfinite(value)


def test_local_lpips_checkpoint_is_pairwise_and_offline(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    class FakeLPIPS(nn.Module):
        def __init__(self, **kwargs) -> None:
            super().__init__()
            assert kwargs["pretrained"] is False
            assert kwargs["pnet_rand"] is True
            self.bias = nn.Parameter(torch.zeros(()))

        def forward(self, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
            return (prediction - target).square().mean(dim=1, keepdim=True) + self.bias

    fake_module = types.ModuleType("lpips")
    fake_module.LPIPS = FakeLPIPS
    monkeypatch.setitem(sys.modules, "lpips", fake_module)
    weights = tmp_path / "lpips.pt"
    torch.save(FakeLPIPS(pretrained=False, pnet_rand=True, spatial=True).state_dict(), weights)
    extractor = load_frozen_lpips(weights, backend="lpips")
    prediction, target, _, _, mask = _inputs()
    value = lpips_style_loss(prediction, target, mask, feature_extractor=extractor)
    assert torch.isfinite(value)
