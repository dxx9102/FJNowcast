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
    """Apply the release graph's threshold-weighted local/global blend.

    The released ONNX graph uses ``Greater`` (strict comparison), not ``GreaterOrEqual``.
    Its constants are approximately ``(0.30857143, 0.27, 0.5714285969734192, 0.05)``;
    Thresholded values form a radial-kernel response that weights a blend between
    each original field value and that field's spatial maximum.
    """

    thresholds = (0.30857143, 0.27, 0.5714285969734192, 0.05)
    channel_indices = (4, 5, 6, 7)

    def __init__(self, kernel_size: int = 15) -> None:
        super().__init__()
        if kernel_size % 2 == 0 or kernel_size < 1:
            raise ValueError("TSP kernel_size must be a positive odd number")
        self.kernel_size = kernel_size
        offsets = torch.arange(kernel_size, dtype=torch.float32) - kernel_size // 2
        distances = torch.sqrt(offsets[:, None].square() + offsets[None, :].square())
        kernel = 1.0 / (1.0 + distances)
        self.register_buffer("radial_kernel", kernel[None, None], persistent=False)

    def forward(self, local: torch.Tensor) -> torch.Tensor:
        if local.ndim != 4 or local.shape[1] != 8:
            raise ValueError("TSP expects local fields with shape [B,8,H,W]")
        selected = local[:, 4:8]
        thresholds = local.new_tensor(self.thresholds).reshape(1, 4, 1, 1)
        active = torch.where(selected > thresholds, selected, torch.zeros_like(selected))
        kernel = self.radial_kernel.to(device=local.device, dtype=local.dtype)
        kernel = kernel.expand(len(self.channel_indices), -1, -1, -1)
        padding = self.kernel_size // 2
        response = F.conv2d(active, kernel, padding=padding, groups=len(self.channel_indices))
        weight = response / (response.amax(dim=(-2, -1), keepdim=True) + 1e-6)
        maximum = selected.amax(dim=(-2, -1), keepdim=True)
        return selected * (1.0 - weight) + maximum * weight


class AffineLayerNorm(nn.Module):
    """Layer normalization with the release graph's unbiased variance.

    The ONNX graph first computes the biased variance, scales it by
    ``n / (n - 1)``, and then applies epsilon.  This is deliberately spelled
    out here because ``F.layer_norm`` uses the biased variance directly.
    """

    def __init__(self, dimension: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dimension))

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return layer_norm_with_optional_weight(values, self.weight, self.eps)


class RMSNorm(nn.Module):
    """Weight-only RMS normalization used by each transformer block."""

    def __init__(self, dimension: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dimension))

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        root_mean_square = values.square().mean(dim=-1, keepdim=True).add(self.eps).sqrt()
        return values / root_mean_square * self.weight


def layer_norm_with_optional_weight(
    values: torch.Tensor,
    weight: torch.Tensor | None = None,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Apply the release graph's unbiased LayerNorm to internal features."""

    mean = values.mean(dim=-1, keepdim=True)
    centered = values - mean
    count = values.shape[-1]
    variance = centered.square().mean(dim=-1, keepdim=True) * (count / (count - 1))
    normalized = centered * torch.rsqrt(variance + eps)
    return normalized if weight is None else normalized * weight


class SinusoidalTimeEncoding(nn.Module):
    """Sin/cos encoding used by each independent scalar time condition.

    ``step`` uses an exponential frequency grid, while ``hour`` and ``doy`` use
    integer Fourier frequencies.  The denominator in the exponential grid is
    the number of frequency pairs: 128 in the released full-size graph.
    """

    def __init__(self, dimension: int, encoding: str = "exponential") -> None:
        super().__init__()
        if dimension < 2 or dimension % 2:
            raise ValueError("time encoding dimension must be an even number >= 2")
        if encoding not in {"exponential", "fourier"}:
            raise ValueError("time encoding must be 'exponential' or 'fourier'")
        self.dimension = dimension
        self.encoding = encoding

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        if value.ndim != 1:
            raise ValueError("time values must have shape [B]")
        half = self.dimension // 2
        indices = torch.arange(half, device=value.device, dtype=value.dtype)
        if self.encoding == "exponential":
            # Equivalent to the Range/Pow/Reciprocal/Einsum chain in ONNX.
            frequencies = torch.exp(indices * (-math.log(10000.0) / half))
            angles = value[:, None] * frequencies[None, :]
        else:
            angles = value[:, None] * (2.0 * math.pi) * indices[None, :]
        return torch.cat((angles.sin(), angles.cos()), dim=-1)


class TimeEmbedding(nn.Module):
    """One scalar sinusoidal embedding followed by the exported SiLU MLP."""

    def __init__(
        self,
        embed_dim: int,
        encoding_dim: int | None = None,
        *,
        shared_bias: bool = False,
        encoding: str | None = None,
    ) -> None:
        super().__init__()
        encoding_dim = encoding_dim or max(2, embed_dim // 4)
        if encoding is None:
            # Shared-bias embeddings use the hour/day Fourier encoding.
            # Keep that construction contract while permitting explicit choice.
            encoding = "fourier" if shared_bias else "exponential"
        self.encoding = SinusoidalTimeEncoding(encoding_dim, encoding)
        self.mlp = nn.Sequential(
            nn.Linear(encoding_dim, embed_dim),
            nn.SiLU(),
            nn.Linear(embed_dim, embed_dim, bias=not shared_bias),
        )
        self.shared_bias = shared_bias

    def forward(
        self, value: torch.Tensor, *, shared_bias_value: torch.Tensor | None = None
    ) -> torch.Tensor:
        result = self.mlp(self.encoding(value))
        if self.shared_bias:
            if shared_bias_value is None:
                raise ValueError("shared time embedding requires its owner bias")
            result = result + shared_bias_value
        return result


class TimeCondition(nn.Module):
    """Backward-compatible wrapper around three independent time embeddings."""

    def __init__(self, embed_dim: int) -> None:
        super().__init__()
        self.step_embed = TimeEmbedding(embed_dim)
        self.hour_embed = TimeEmbedding(embed_dim, shared_bias=True)
        self.doy_embed = TimeEmbedding(embed_dim, shared_bias=True)

    def forward(self, step: torch.Tensor, hour: torch.Tensor, doy: torch.Tensor) -> torch.Tensor:
        bias = self.step_embed.mlp[2].bias
        return (
            self.step_embed(step)
            + self.hour_embed(hour, shared_bias_value=bias)
            + self.doy_embed(doy, shared_bias_value=bias)
        )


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
    """Global attention with the release graph's public class name.

    ``window_size`` is retained for constructor compatibility but is not used:
    the published ONNX graph attends over the full flattened spatial sequence.
    The full release uses 24 heads of width 42 (1008 projected dimensions),
    with 9216 tokens at 8x8 patch scale.
    """

    def __init__(self, embed_dim: int, heads: int, head_dim: int, window_size: int = 8) -> None:
        super().__init__()
        if head_dim % 2:
            raise ValueError("head_dim must be even for rotary position encoding")
        self.heads = heads
        self.head_dim = head_dim
        self.attention_dim = heads * head_dim
        self.window_size = window_size
        self.wq = nn.Linear(embed_dim, self.attention_dim, bias=False)
        self.wk = nn.Linear(embed_dim, self.attention_dim, bias=False)
        self.wv = nn.Linear(embed_dim, self.attention_dim, bias=False)
        self.wo = nn.Linear(self.attention_dim, embed_dim, bias=False)
        self.register_buffer("_rope_cosine", torch.empty(0, dtype=torch.float32), persistent=False)
        self.register_buffer("_rope_sine", torch.empty(0, dtype=torch.float32), persistent=False)

    def _apply(self, fn, recurse: bool = True):
        # Module conversions can round non-persistent float32 tables through a
        # lower precision dtype. Rebuild the cache after any module conversion.
        self._rope_cosine = torch.empty(0, dtype=torch.float32, device=self._rope_cosine.device)
        self._rope_sine = torch.empty(0, dtype=torch.float32, device=self._rope_sine.device)
        return super()._apply(fn, recurse=recurse)

    def _rope_tables(self, sequence_length: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        """Return cached RoPE tables with release-equivalent BF16 rounding."""

        pair_count = self.head_dim // 2
        cached_length = self._rope_cosine.shape[1] if self._rope_cosine.ndim == 4 else 0
        if cached_length < sequence_length or self._rope_cosine.dtype != torch.float32:
            # The release graph materializes the trigonometric tables in float32,
            # then rounds each table through BF16 before using float32 values.
            with torch.inference_mode(False), torch.no_grad():
                indices = torch.arange(pair_count, dtype=torch.float32, device="cpu")
                inverse_frequencies = 1.0 / (10000.0 ** (2.0 * indices / self.head_dim))
                positions = torch.arange(sequence_length, dtype=torch.float32, device="cpu")
                angles = positions[:, None] * inverse_frequencies[None, :]
                cosine = angles.cos().to(torch.bfloat16).to(torch.float32)
                sine = angles.sin().to(torch.bfloat16).to(torch.float32)
                cosine = cosine[None, :, None, :].to(device=device)
                sine = sine[None, :, None, :].to(device=device)
            self._rope_cosine = cosine
            self._rope_sine = sine
        elif self._rope_cosine.device != device:
            # Device migration occurs at most once per cached table length.
            with torch.inference_mode(False), torch.no_grad():
                self._rope_cosine = self._rope_cosine.to(device=device)
                self._rope_sine = self._rope_sine.to(device=device)
        return self._rope_cosine[:, :sequence_length], self._rope_sine[:, :sequence_length]

    def _apply_rope(self, values: torch.Tensor) -> torch.Tensor:
        """Rotate adjacent even/odd channels by their one-dimensional position."""

        sequence_length = values.shape[1]
        cosine, sine = self._rope_tables(sequence_length, values.device)
        cosine = cosine.to(dtype=values.dtype)
        sine = sine.to(dtype=values.dtype)
        pair_count = self.head_dim // 2
        pairs = values.reshape(*values.shape[:-1], pair_count, 2)
        even, odd = pairs.unbind(dim=-1)
        rotated = torch.stack(
            (even * cosine - odd * sine, even * sine + odd * cosine),
            dim=-1,
        )
        return rotated.reshape(values.shape)

    def _prepare_qkv(self, tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Build RoPE-transposed Q/K/V with ONNX's pre-matmul Q/K scaling."""

        batch, length, _ = tokens.shape
        q = self.wq(tokens).reshape(batch, length, self.heads, self.head_dim)
        k = self.wk(tokens).reshape(batch, length, self.heads, self.head_dim)
        v = self.wv(tokens).reshape(batch, length, self.heads, self.head_dim)
        q = self._apply_rope(q).transpose(1, 2)
        k = self._apply_rope(k).transpose(1, 2)

        # The release graph computes this factor in float32 and multiplies Q and
        # K independently before QK matmul.  Keep the same operation order so
        # softmax accumulation sees the same rounding path.
        dimension = tokens.new_tensor(float(self.head_dim))
        scaling = torch.sqrt(1.0 / torch.sqrt(dimension))
        return q * scaling, k * scaling, v.transpose(1, 2)

    def forward(self, tokens: torch.Tensor, height: int, width: int) -> torch.Tensor:
        batch, length, _ = tokens.shape
        if length != height * width:
            raise ValueError("token length does not match spatial dimensions")
        q, k, v = self._prepare_qkv(tokens)
        attention = q @ k.transpose(-2, -1)
        values = (attention.softmax(dim=-1) @ v).transpose(1, 2).reshape(batch, length, self.attention_dim)
        return self.wo(values)


class AdaLNGEGLUBlock(nn.Module):
    """A two-residual AdaLN block with ONNX state-dict names."""

    def __init__(self, embed_dim: int, heads: int, head_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.norm1 = RMSNorm(embed_dim)
        self.norm2 = RMSNorm(embed_dim)
        # Index 1 carries the only block initializer, ``adaln.1.weight/bias``.
        self.adaln = nn.Sequential(nn.SiLU(), nn.Linear(embed_dim, embed_dim * 4))
        self.attn = WindowSelfAttention(embed_dim, heads, head_dim)
        self.mlp = GEGLU(embed_dim, hidden_dim)

    def forward(self, tokens: torch.Tensor, condition: torch.Tensor, height: int, width: int) -> torch.Tensor:
        attn_scale, attn_gate, mlp_scale, mlp_gate = self.adaln(condition).chunk(4, dim=-1)
        normalized = self.norm1(tokens) * (1 + attn_scale[:, None])
        tokens = tokens + attn_gate[:, None] * self.attn(normalized, height, width)
        normalized = self.norm2(tokens) * (1 + mlp_scale[:, None])
        return tokens + mlp_gate[:, None] * self.mlp(normalized)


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
        normalized = layer_norm_with_optional_weight(projected)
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
