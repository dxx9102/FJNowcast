"""Building blocks for the PyTorch model and its published ONNX graph.

The names in this module intentionally mirror the public ONNX initializer names.
In particular, attention uses four independent projections and normalization is
affine with a weight-only parameter.  This is a little more explicit than using
``nn.MultiheadAttention`` or ``nn.LayerNorm`` and makes weight auditing possible.
The feed-forward gate is the release graph's exact GELU (GEGLU), while the
legacy ``SwiGLU`` symbol remains an alias for state-dict compatibility.
"""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


class TSP(nn.Module):
    """Threshold-sustained pooling for WS/GS/CR/TP.

    The released ONNX graph uses ``Greater`` (strict comparison), not ``GreaterOrEqual``.
    Its constants are approximately ``(0.30857143, 0.27, 0.64285714, 0.05)``;
    these values therefore take precedence over the older reproduction table.
    """

    thresholds = (0.30857143, 0.27, 0.64285714, 0.05)
    channel_indices = (4, 5, 6, 7)

    def __init__(self, kernel_size: int = 15) -> None:
        super().__init__()
        if kernel_size % 2 == 0 or kernel_size < 1:
            raise ValueError("TSP kernel_size must be a positive odd number")
        self.kernel_size = kernel_size

    def forward(self, local: torch.Tensor) -> torch.Tensor:
        if local.ndim != 4 or local.shape[1] != 8:
            raise ValueError("TSP expects local fields with shape [B,8,H,W]")
        channels = []
        padding = self.kernel_size // 2
        for channel, threshold in zip(self.channel_indices, self.thresholds):
            # ONNX Greater is strict.  Keeping the comparison in tensor space also
            # preserves the input dtype when the result is consumed by a projection.
            values = (local[:, channel : channel + 1] > threshold).to(local.dtype)
            channels.append(F.max_pool2d(values, self.kernel_size, stride=1, padding=padding))
        return torch.cat(channels, dim=1)


class AffineLayerNorm(nn.Module):
    """Layer normalization with the ONNX-compatible weight-only affine term."""

    def __init__(self, dimension: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dimension))

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        mean = values.mean(dim=-1, keepdim=True)
        variance = (values - mean).square().mean(dim=-1, keepdim=True)
        return (values - mean) * torch.rsqrt(variance + self.eps) * self.weight


class SinusoidalTimeEncoding(nn.Module):
    """Sin/cos encoding used by each independent scalar time condition."""

    def __init__(self, dimension: int) -> None:
        super().__init__()
        if dimension < 2 or dimension % 2:
            raise ValueError("time encoding dimension must be an even number >= 2")
        self.dimension = dimension

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        if value.ndim != 1:
            raise ValueError("time values must have shape [B]")
        half = self.dimension // 2
        # Equivalent to the Range/Pow/Reciprocal/Einsum chain in ONNX.
        frequencies = torch.exp(
            torch.arange(half, device=value.device, dtype=value.dtype)
            * (-math.log(10000.0) / max(half - 1, 1))
        )
        angles = value[:, None] * frequencies[None, :]
        return torch.cat((angles.sin(), angles.cos()), dim=-1)


class TimeEmbedding(nn.Module):
    """One scalar sinusoidal embedding followed by the exported SiLU MLP."""

    def __init__(
        self,
        embed_dim: int,
        encoding_dim: int | None = None,
        *,
        bias: nn.Parameter | None = None,
    ) -> None:
        super().__init__()
        encoding_dim = encoding_dim or max(2, embed_dim // 4)
        self.encoding = SinusoidalTimeEncoding(encoding_dim)
        self.mlp = nn.Sequential(
            nn.Linear(encoding_dim, embed_dim),
            nn.SiLU(),
            nn.Linear(embed_dim, embed_dim, bias=bias is None),
        )
        if bias is not None:
            # ONNX exports hour/doy's final bias through Identity nodes tied to
            # step_embed.mlp.2.bias.  Keep the tie explicit without inventing two
            # additional independent initializers.
            # Bypass ``nn.Module.__setattr__`` so this reference does not become
            # a second state-dict entry.  The owning step embedding remains the
            # sole serialized parameter, matching ONNX Identity_0/Identity_1.
            object.__setattr__(self, "_shared_bias_ref", bias)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        result = self.mlp(self.encoding(value))
        if hasattr(self, "_shared_bias_ref"):
            result = result + self._shared_bias_ref
        return result


class TimeCondition(nn.Module):
    """Backward-compatible wrapper around three independent time embeddings."""

    def __init__(self, embed_dim: int) -> None:
        super().__init__()
        self.step_embed = TimeEmbedding(embed_dim)
        self.hour_embed = TimeEmbedding(embed_dim, bias=self.step_embed.mlp[2].bias)
        self.doy_embed = TimeEmbedding(embed_dim, bias=self.step_embed.mlp[2].bias)

    def forward(self, step: torch.Tensor, hour: torch.Tensor, doy: torch.Tensor) -> torch.Tensor:
        return self.step_embed(step) + self.hour_embed(hour) + self.doy_embed(doy)


class GEGLU(nn.Module):
    """Weight-only GEGLU matching the released ``mlp.fc1``/``fc2`` tensors.

    The published graph uses the exact (Erf-based) GELU operator for the gate.
    Keeping the two linear layers unchanged preserves the ONNX state-dict names
    while making the activation numerically identical to the graph.
    """

    def __init__(self, embed_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(embed_dim, hidden_dim * 2, bias=False)
        self.fc2 = nn.Linear(hidden_dim, embed_dim, bias=False)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        content, gate = self.fc1(values).chunk(2, dim=-1)
        return self.fc2(content * F.gelu(gate, approximate="none"))


# Compatibility name retained for callers of the initial reconstruction pass.
SwiGLU = GEGLU


class WindowSelfAttention(nn.Module):
    """Window attention with independent q/k/v projections.

    The full release uses 24 heads of width 42 (1008 projected dimensions) and
    non-overlapping 8x8 windows.  Tiny follows the same operation with reduced
    dimensions.  Padding and cropping keep arbitrary divisible test grids valid.
    """

    def __init__(self, embed_dim: int, heads: int, head_dim: int, window_size: int = 8) -> None:
        super().__init__()
        self.heads = heads
        self.head_dim = head_dim
        self.attention_dim = heads * head_dim
        self.window_size = window_size
        self.wq = nn.Linear(embed_dim, self.attention_dim, bias=False)
        self.wk = nn.Linear(embed_dim, self.attention_dim, bias=False)
        self.wv = nn.Linear(embed_dim, self.attention_dim, bias=False)
        self.wo = nn.Linear(self.attention_dim, embed_dim, bias=False)

    def forward(self, tokens: torch.Tensor, height: int, width: int) -> torch.Tensor:
        batch, length, embed_dim = tokens.shape
        if length != height * width:
            raise ValueError("token length does not match spatial dimensions")
        window = self.window_size
        padded_height = math.ceil(height / window) * window
        padded_width = math.ceil(width / window) * window
        grid = tokens.reshape(batch, height, width, embed_dim)
        grid = F.pad(grid, (0, 0, 0, padded_width - width, 0, padded_height - height))
        windows = grid.reshape(
            batch,
            padded_height // window,
            window,
            padded_width // window,
            window,
            embed_dim,
        )
        windows = windows.permute(0, 1, 3, 2, 4, 5).reshape(-1, window * window, embed_dim)
        q = self.wq(windows).reshape(-1, window * window, self.heads, self.head_dim).transpose(1, 2)
        k = self.wk(windows).reshape(-1, window * window, self.heads, self.head_dim).transpose(1, 2)
        v = self.wv(windows).reshape(-1, window * window, self.heads, self.head_dim).transpose(1, 2)
        attention = (q @ k.transpose(-2, -1)) * (self.head_dim**-0.5)
        values = (attention.softmax(dim=-1) @ v).transpose(1, 2).reshape(
            -1, window * window, self.attention_dim
        )
        values = self.wo(values).reshape(
            batch,
            padded_height // window,
            padded_width // window,
            window,
            window,
            embed_dim,
        )
        values = values.permute(0, 1, 3, 2, 4, 5).reshape(batch, padded_height, padded_width, embed_dim)
        return values[:, :height, :width].reshape(batch, length, embed_dim)


class AdaLNGEGLUBlock(nn.Module):
    """A two-residual AdaLN block with ONNX state-dict names."""

    def __init__(self, embed_dim: int, heads: int, head_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.norm1 = AffineLayerNorm(embed_dim)
        self.norm2 = AffineLayerNorm(embed_dim)
        # Index 1 carries the only block initializer, ``adaln.1.weight/bias``.
        self.adaln = nn.Sequential(nn.SiLU(), nn.Linear(embed_dim, embed_dim * 4))
        self.attn = WindowSelfAttention(embed_dim, heads, head_dim)
        self.mlp = GEGLU(embed_dim, hidden_dim)

    def forward(self, tokens: torch.Tensor, condition: torch.Tensor, height: int, width: int) -> torch.Tensor:
        scale1, shift1, scale2, shift2 = self.adaln(condition).chunk(4, dim=-1)
        normalized = self.norm1(tokens) * (1 + scale1[:, None]) + shift1[:, None]
        tokens = tokens + self.attn(normalized, height, width)
        normalized = self.norm2(tokens) * (1 + scale2[:, None]) + shift2[:, None]
        return tokens + self.mlp(normalized)


class StaticEmbedding(nn.Module):
    """Convolve the two static fields and flatten them into tokens."""

    def __init__(self, embed_dim: int, patch_size: int) -> None:
        super().__init__()
        self.proj = nn.Conv2d(2, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.norm = AffineLayerNorm(embed_dim)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        projected = self.proj(values)
        return self.norm(projected.flatten(2).transpose(1, 2))


class PatchEmbedding(nn.Module):
    """Project flattened history frames into normalized patch tokens."""

    def __init__(self, input_channels: int, embed_dim: int, patch_size: int) -> None:
        super().__init__()
        self.input_proj = nn.Conv2d(input_channels, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.norm = AffineLayerNorm(embed_dim)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        projected = self.input_proj(values)
        return self.norm(projected.flatten(2).transpose(1, 2))


class PredictionBranch(nn.Module):
    """One upper/lower channel prediction branch from the published graph."""

    def __init__(self, embed_dim: int, output_channels: int, patch_size: int) -> None:
        super().__init__()
        self.adaln = nn.Module()
        self.adaln.scale_shift = nn.Sequential(nn.SiLU(), nn.Linear(embed_dim, embed_dim * 2))
        self.linear = nn.Linear(embed_dim, embed_dim)
        self.deconv = nn.Module()
        self.deconv.deconv = nn.ConvTranspose2d(
            embed_dim,
            output_channels,
            kernel_size=11,
            stride=patch_size,
            padding=1,
        )

    def forward(
        self,
        tokens: torch.Tensor,
        condition: torch.Tensor,
        height: int,
        width: int,
        output_size: int,
    ) -> torch.Tensor:
        projected = self.linear(tokens)
        mean = projected.mean(dim=-1, keepdim=True)
        variance = (projected - mean).square().mean(dim=-1, keepdim=True)
        normalized = (projected - mean) * torch.rsqrt(variance + 1e-5)
        scale, shift = self.adaln.scale_shift(condition).chunk(2, dim=-1)
        tokens = normalized * (1 + scale[:, None]) + shift[:, None]
        features = tokens.transpose(1, 2).reshape(tokens.shape[0], -1, height, width)
        output = self.deconv.deconv(features)
        return output[..., :output_size, :output_size]


class StagePredictionHead(nn.Module):
    """Compatibility wrapper for callers of the pre-alignment component."""

    def __init__(self, embed_dim: int, output_channels: int, patch_size: int) -> None:
        super().__init__()
        # The release graph has two ConvTranspose initializers with shape
        # [1024, 4, 11, 11] at full scale.  They split the output channels,
        # then concatenate along channel dimension; they do not split space.
        self.upper_head = PredictionBranch(embed_dim, output_channels // 2, patch_size)
        self.lower_head = PredictionBranch(embed_dim, output_channels - output_channels // 2, patch_size)

    def forward(
        self,
        tokens: torch.Tensor,
        condition: torch.Tensor,
        height: int,
        width: int,
        output_size: int,
    ) -> torch.Tensor:
        upper = self.upper_head(tokens, condition, height, width, output_size)
        lower = self.lower_head(tokens, condition, height, width, output_size)
        return torch.cat((upper, lower), dim=1)


class ASF(nn.Module):
    """Adaptive stage fusion with the ONNX sigmoid/lerp behavior."""

    def __init__(self, channels: int = 8, initial_alpha: tuple[float, ...] | None = None) -> None:
        super().__init__()
        values = initial_alpha or (10.0, 10.0, 10.0, 10.0, 0.0, 0.0, 10.0, 10.0)
        if len(values) != channels:
            raise ValueError("ASF initialization must match output channels")
        self.raw_alpha = nn.Parameter(torch.tensor(values, dtype=torch.float32))

    def forward(self, previous: torch.Tensor, current: torch.Tensor) -> torch.Tensor:
        if previous.shape != current.shape or previous.ndim != 4 or previous.shape[1] != self.raw_alpha.numel():
            raise ValueError("ASF expects matching [B,8,H,W] fields")
        gate = self.raw_alpha.sigmoid().reshape(1, -1, 1, 1)
        return torch.lerp(previous, current, gate)


# Public aliases retained for code written against the first reproduction pass.
TemporalEmbedding = TimeCondition
AdaLNSwiGLUBlock = AdaLNGEGLUBlock
AdaLNBlock = AdaLNGEGLUBlock
