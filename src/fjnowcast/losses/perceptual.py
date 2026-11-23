"""Dependency-injected LPIPS-style loss for offline reproducible tests."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path

import torch
from torch import nn

from fjnowcast.losses.basic import (
    SEVERE_CHANNELS,
    broadcast_valid_mask,
    masked_mean,
    severe_to_unit,
)


class _PairwiseLPIPS(nn.Module):
    """Expose a pairwise LPIPS module through the loss' callable contract."""

    pairwise = True

    def __init__(self, network: nn.Module) -> None:
        super().__init__()
        self.network = network

    def forward(self, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return self.network(prediction, target)


def _features(extractor: Callable[[torch.Tensor], object], values: torch.Tensor) -> list[torch.Tensor]:
    output = extractor(values)
    if isinstance(output, torch.Tensor):
        return [output]
    if isinstance(output, (tuple, list)) and all(isinstance(item, torch.Tensor) for item in output):
        return list(output)
    raise TypeError("feature extractor must return a Tensor or a sequence of Tensors")


def lpips_style_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    feature_extractor: Callable[[torch.Tensor], object] | nn.Module | None,
    channels: tuple[int, ...] = SEVERE_CHANNELS,
) -> torch.Tensor:
    """Compare four variables after single-channel-to-RGB and [-1,1] mapping.

    A feature extractor is required explicitly. This prevents an offline training run
    from silently substituting a random VGG for missing published weights.
    """

    if feature_extractor is None:
        raise RuntimeError("LPIPS weights/features are unavailable; inject a frozen feature extractor")
    if prediction.shape != target.shape or prediction.ndim != 5:
        raise ValueError("LPIPS-style loss expects [B,1,8,H,W] tensors")
    mask = broadcast_valid_mask(valid_mask, target)[:, 0]
    bounded_prediction = severe_to_unit(prediction, channels)
    bounded_target = severe_to_unit(target, channels)
    terms = []
    for position, channel in enumerate(channels):
        pred = bounded_prediction[:, position : position + 1].repeat(1, 3, 1, 1) * 2 - 1
        truth = bounded_target[:, position : position + 1].repeat(1, 3, 1, 1) * 2 - 1
        if getattr(feature_extractor, "pairwise", False):
            pairwise_value = feature_extractor(pred, truth)
            if not isinstance(pairwise_value, torch.Tensor):
                raise TypeError("pairwise LPIPS extractor must return a Tensor")
            difference = pairwise_value
            if difference.ndim == 2:
                difference = difference[:, :, None, None]
            if difference.ndim != 4:
                raise ValueError("pairwise LPIPS extractor must return [B,C,H,W] or [B,C]")
            if difference.shape[1] != 1:
                difference = difference.mean(dim=1, keepdim=True)
        else:
            pred_features = _features(feature_extractor, pred)
            truth_features = _features(feature_extractor, truth)
            if len(pred_features) != len(truth_features):
                raise ValueError("feature extractor returned inconsistent feature levels")
            differences = []
            for pred_feature, truth_feature in zip(pred_features, truth_features):
                differences.append((pred_feature - truth_feature).square().mean(dim=1, keepdim=True))
            difference = torch.stack(differences).mean(dim=0)
        resized_mask = mask[:, channel : channel + 1].to(difference.dtype)
        if difference.shape[-2:] != resized_mask.shape[-2:]:
            resized_mask = torch.nn.functional.interpolate(resized_mask, size=difference.shape[-2:], mode="nearest")
        terms.append(masked_mean(difference, resized_mask.bool()))
    return torch.stack(terms).mean()


def load_frozen_lpips(
    weights_path: str | Path | None,
    *,
    backend: str = "lpips",
    device: torch.device | str = "cpu",
) -> nn.Module:
    """Load an explicitly supplied, frozen LPIPS/VGG feature network.

    No constructor in this function is allowed to download weights.  A missing
    package or file is reported at startup with the expected local-cache
    remedy, which is important for reproducible offline training.
    """

    if weights_path is None:
        weights_path = ""
    path = Path(weights_path).expanduser()
    if not weights_path:
        raise RuntimeError(
            "LPIPS is enabled but no frozen weight path was configured. "
            "Install the optional lpips/torchvision dependency and set loss.lpips_weights "
            "to a locally cached checkpoint; external downloads are disabled."
        )
    if not path.is_file():
        raise RuntimeError(
            f"LPIPS weight file does not exist: {path}. Place the verified VGG/LPIPS checkpoint "
            "in the local cache and configure loss.lpips_weights; external downloads are disabled."
        )
    backend = str(backend).lower()
    if backend == "lpips":
        try:
            import lpips
        except ImportError as exc:
            raise RuntimeError(
                "LPIPS weights were configured but the 'lpips' package is unavailable. "
                "Install the optional lpips dependency in the active environment."
            ) from exc
        try:
            # pnet_rand=True is intentional: the local checkpoint below is the
            # sole source of VGG/LPIPS weights, so construction cannot trigger a
            # torch.hub download of the default VGG weights.
            network = lpips.LPIPS(net="vgg", pretrained=False, pnet_rand=True, spatial=True)
        except TypeError as exc:
            raise RuntimeError(
                "the installed lpips package does not expose the offline pnet_rand/spatial contract"
            ) from exc
        try:
            state = torch.load(path, map_location="cpu", weights_only=False)
        except TypeError:
            state = torch.load(path, map_location="cpu")
        if isinstance(state, Mapping):
            state = state.get("state_dict", state)
        if isinstance(state, Mapping) and state and all(str(key).startswith("module.") for key in state):
            state = {str(key)[len("module.") :]: value for key, value in state.items()}
        network.load_state_dict(state, strict=True)
        network = _PairwiseLPIPS(network)
    elif backend in {"vgg", "torchvision_vgg"}:
        try:
            from torchvision.models import vgg16
        except ImportError as exc:
            raise RuntimeError(
                "VGG LPIPS weights were configured but torchvision is unavailable. "
                "Install the optional torchvision dependency in the active environment."
            ) from exc
        network = vgg16(weights=None).features
        try:
            state = torch.load(path, map_location="cpu", weights_only=False)
        except TypeError:
            state = torch.load(path, map_location="cpu")
        if isinstance(state, Mapping):
            state = state.get("state_dict", state)
        network.load_state_dict(state, strict=True)
    else:
        raise ValueError("LPIPS backend must be 'lpips' or 'torchvision_vgg'")
    network = network.to(device).eval()
    for parameter in network.parameters():
        parameter.requires_grad_(False)
    return network


build_lpips_extractor = load_frozen_lpips
