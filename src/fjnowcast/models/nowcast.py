"""Public FuXi-Nowcast interface and ONNX-shaped four-stage decoder."""

from __future__ import annotations

from collections.abc import MutableMapping
from dataclasses import dataclass

import torch
from torch import nn

from fjnowcast.data.normalization import LOCAL_MEAN, LOCAL_SCALE
from fjnowcast.models.components import (
    TSP,
    AdaLNSwiGLUBlock,
    PatchEmbedding,
    StagePredictionHead,
    StaticEmbedding,
    TimeEmbedding,
)
from fjnowcast.models.config import ModelConfig, load_model_config


@dataclass
class ForecastOutput:
    """Outputs shared by PyTorch, rollout, and ONNX alignment tools."""

    next_history: torch.Tensor
    prediction: torch.Tensor
    tp_logits: torch.Tensor | None


class DecoderLayer(nn.Module):
    """A named stage wrapper so state keys use ``layers.i.blocks.j``."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(
            [
                AdaLNSwiGLUBlock(
                    config.embed_dim,
                    config.attention_heads,
                    config.head_dim,
                    config.swiglu_hidden_dim,
                )
                for _ in range(config.blocks_per_stage)
            ]
        )


class FuXiDecoder(nn.Module):
    """Decoder whose parameter names and branch layout mirror the release graph."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        model = config
        self.patch_embed = PatchEmbedding(
            model.history_frames * model.input_channels,
            model.embed_dim,
            model.patch_size,
        )
        self.const_embed = StaticEmbedding(model.embed_dim, model.patch_size)
        self.step_embed = TimeEmbedding(model.embed_dim)
        # The ONNX graph has Identity nodes for these two final biases.  They are
        # tied to step_embed.mlp.2.bias rather than being independent tensors.
        self.hour_embed = TimeEmbedding(model.embed_dim, shared_bias=True)
        self.doy_embed = TimeEmbedding(model.embed_dim, shared_bias=True)
        self.tsp = TSP(model.tsp_kernel)
        self.layers = nn.ModuleList([DecoderLayer(model) for _ in range(model.stages)])
        self.pred_layer = nn.ModuleList(
            [StagePredictionHead(model.embed_dim, model.output_channels, model.patch_size)]
        )
        self.alpha_layer = nn.ParameterList(
            [
                nn.Parameter(
                    torch.tensor(
                        (10.0, 10.0, 10.0, 10.0, 0.0, 0.0, 10.0, 10.0),
                        dtype=torch.float32,
                    )
                )
            ]
        )

    @staticmethod
    def _fuse(previous: torch.Tensor, current: torch.Tensor, alpha: torch.Tensor) -> torch.Tensor:
        gate = alpha.sigmoid().reshape(1, -1, 1, 1)
        return torch.lerp(previous, current, gate)

    def forward(
        self,
        network_history: torch.Tensor,
        local_history: torch.Tensor,
        static_fields: torch.Tensor,
        step: torch.Tensor,
        hour: torch.Tensor,
        doy: torch.Tensor,
        *,
        output_size: int,
        capture: MutableMapping[str, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        model = self._config
        batch = network_history.shape[0]
        height = network_history.shape[-2]
        width = network_history.shape[-1]
        expected_local_shape = (
            batch,
            model.history_frames,
            model.output_channels,
            height,
            width,
        )
        if tuple(local_history.shape) != expected_local_shape:
            raise ValueError(
                "local_history must have shape "
                f"[B,{model.history_frames},{model.output_channels},{height},{width}]"
            )
        # The release graph applies TSP to all history frames: Slice_1 selects
        # their last four local channels, the TSP nodes run on [B*F,4,H,W], and
        # ScatterND writes the results back into channels 74:78 of every frame.
        # This is deterministic input sanitization, not a learned projection.
        flat_local = local_history.reshape(
            batch * model.history_frames,
            model.output_channels,
            height,
            width,
        )
        tsp_values = self.tsp(flat_local)
        if capture is not None:
            capture["tsp.output"] = tsp_values.detach()
        local_offset = model.input_channels - 8
        expected_tsp_shape = (
            batch * model.history_frames,
            len(TSP.channel_indices),
            height,
            width,
        )
        if tsp_values.shape != expected_tsp_shape:
            raise ValueError("TSP must return four severe-weather channels on the input grid")
        network_history = network_history.clone()
        tsp_history = tsp_values.reshape(
            batch,
            model.history_frames,
            len(TSP.channel_indices),
            height,
            width,
        )
        for output_index, local_index in enumerate(TSP.channel_indices):
            network_history[:, :, local_offset + local_index] = tsp_history[
                :, :, output_index
            ]
        if capture is not None:
            capture["history.sanitized"] = network_history.detach()
        output_history = network_history.reshape(
            batch, model.history_frames, model.input_channels, height, width
        )[:, -2:, -model.output_channels :]
        flat_history = network_history.reshape(batch, model.history_frames * model.input_channels, height, width)
        patch_tokens = self.patch_embed(flat_history)
        static_tokens = self.const_embed(static_fields)
        if static_tokens.shape[1] != patch_tokens.shape[1]:
            raise ValueError("static and history embeddings produced different token grids")
        tokens = patch_tokens + static_tokens
        if capture is not None:
            capture["patch.norm"] = patch_tokens.detach()
            capture["static.norm"] = static_tokens.detach()
            capture["tokens.patch_plus_static"] = tokens.detach()
        token_height = height // model.patch_size
        token_width = width // model.patch_size
        shared_time_bias = self.step_embed.mlp[2].bias
        condition = (
            self.step_embed(step)
            + self.hour_embed(hour, shared_bias_value=shared_time_bias)
            + self.doy_embed(doy, shared_bias_value=shared_time_bias)
        )
        if capture is not None:
            capture["time.condition"] = condition.detach()
        for stage_index, layer in enumerate(self.layers):
            for block_index, block in enumerate(layer.blocks):
                tokens = block(tokens, condition, token_height, token_width)
                if capture is not None:
                    capture[f"block.{stage_index}.{block_index}.output"] = tokens.detach()
        # The release graph adds the normalized patch tokens once, after block 24.
        final_tokens = tokens + patch_tokens
        if capture is not None:
            capture["decoder.final_residual"] = final_tokens.detach()
        prediction = self.pred_layer[0](
            final_tokens, condition, token_height, token_width, output_size
        )
        if capture is not None:
            capture["prediction.normalized"] = prediction.detach()
        fused = self._fuse(local_history[:, -1], prediction, self.alpha_layer[0])
        if capture is not None:
            capture["prediction.fused"] = fused.detach()
        return fused, final_tokens, output_history

    @property
    def _config(self) -> ModelConfig:
        # Assigned by FuXiNowcast after module construction.  Keeping this as a
        # property avoids an extra state-dict entry for configuration metadata.
        return self.__config

    @_config.setter
    def _config(self, value: ModelConfig) -> None:
        self.__config = value


class FuXiNowcast(nn.Module):
    """Four-stage environment-conditioned nowcasting network.

    The root buffers ``mean``, ``std``, and ``const`` correspond directly to the
    three non-network ONNX initializers.  ``decoder`` then follows the published
    ``patch_embed/const_embed/time/layers/pred_layer/alpha_layer`` hierarchy.
    """

    def __init__(self, config: ModelConfig | str = "tiny") -> None:
        super().__init__()
        self.config = load_model_config(config) if isinstance(config, str) else config
        model = self.config
        self.register_buffer("mean", torch.tensor(LOCAL_MEAN, dtype=torch.float32).reshape(8, 1, 1))
        self.register_buffer("std", torch.tensor(LOCAL_SCALE, dtype=torch.float32).reshape(8, 1, 1))
        # The release initializer is a [1,2,768,768] static field.  Tiny uses the
        # same interface at its reduced spatial size; callers may replace this
        # buffer with extracted ONNX values before inference.
        self.register_buffer("const", torch.zeros(1, 2, model.input_size, model.input_size, dtype=torch.float32))
        self.decoder = FuXiDecoder(model)
        self.decoder._config = model
        # TP classification is auxiliary and intentionally outside the published
        # ONNX weight mapping.  It remains available for training/unit tests.
        self.tp_head = nn.ConvTranspose2d(
            model.embed_dim,
            model.tp_classes,
            kernel_size=11,
            stride=model.patch_size,
            padding=1,
        )

    @property
    def local_mean(self) -> torch.Tensor:
        """Compatibility view with the historical ``[1,1,8,1,1]`` shape."""

        return self.mean.reshape(1, 1, 8, 1, 1)

    @property
    def local_scale(self) -> torch.Tensor:
        """Compatibility view with the historical ``[1,1,8,1,1]`` shape."""

        return self.std.reshape(1, 1, 8, 1, 1)

    def _normalize_local(self, values: torch.Tensor) -> torch.Tensor:
        return (values - self.mean.reshape(1, 1, 8, 1, 1)) / self.std.reshape(1, 1, 8, 1, 1)

    def _denormalize_local(self, values: torch.Tensor) -> torch.Tensor:
        return values * self.std.reshape(1, 1, 8, 1, 1) + self.mean.reshape(1, 1, 8, 1, 1)

    def _validate_inputs(
        self,
        history: torch.Tensor,
        step: torch.Tensor,
        hour: torch.Tensor,
        doy: torch.Tensor,
    ) -> None:
        model = self.config
        expected = (model.history_frames, model.input_channels, model.input_size, model.input_size)
        if history.ndim != 5 or tuple(history.shape[1:]) != expected:
            raise ValueError(f"history must have shape [B,{expected[0]},{expected[1]},{expected[2]},{expected[3]}]")
        if history.dtype != torch.float32:
            raise TypeError("history must use torch.float32")
        batch = history.shape[0]
        for name, value in (("step", step), ("hour", hour), ("doy", doy)):
            if value.shape != (batch,) or value.dtype != torch.float32:
                raise TypeError(f"{name} must have shape [B] and dtype torch.float32")
            if value.device != history.device:
                raise ValueError(f"{name} must be on the same device as history")
            if not torch.isfinite(value).all():
                raise ValueError(f"{name} contains non-finite values")

    def forward(
        self,
        history: torch.Tensor,
        step: torch.Tensor,
        hour: torch.Tensor,
        doy: torch.Tensor,
        *,
        return_aux: bool = False,
        capture: MutableMapping[str, torch.Tensor] | None = None,
    ) -> ForecastOutput:
        self._validate_inputs(history, step, hour, doy)
        model = self.config
        batch = history.shape[0]
        local_history_physical = history[:, :, model.input_channels - model.output_channels :]
        local_history = self._normalize_local(local_history_physical)
        local_history = torch.where(torch.isnan(local_history), 0.0, local_history)
        clip_limit = 3.3895314e38
        local_history = local_history.clamp(min=-clip_limit, max=clip_limit)
        if capture is not None:
            capture["normalized.last_local"] = local_history[:, -1].detach()
        # Atmosphere is supplied in the representation expected by the release
        # model; the eight local channels cross the explicit mean/std boundary.
        network_history = torch.cat((history[:, :, :70], local_history), dim=2)
        static_fields = self.const.to(device=history.device, dtype=history.dtype).expand(batch, -1, -1, -1)
        prediction_normalized, final_tokens, decoder_history = self.decoder(
            network_history,
            local_history,
            static_fields,
            step,
            hour,
            doy,
            output_size=model.input_size,
            capture=capture,
        )
        prediction = self._denormalize_local(prediction_normalized.unsqueeze(1))
        cleaned_local_history = self._denormalize_local(decoder_history)
        next_history = torch.cat((cleaned_local_history, prediction), dim=1)
        if capture is not None:
            capture["denormalized.prediction"] = prediction.detach()
            capture["next_history"] = next_history.detach()
        tp_logits = None
        if return_aux:
            token_height = model.input_size // model.patch_size
            token_width = model.input_size // model.patch_size
            feature_map = final_tokens.transpose(1, 2).reshape(batch, model.embed_dim, token_height, token_width)
            tp_logits = self.tp_head(feature_map)
            tp_logits = tp_logits[..., : model.input_size, : model.input_size]
        return ForecastOutput(next_history=next_history, prediction=prediction, tp_logits=tp_logits)

