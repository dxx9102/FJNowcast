import copy
import math
from pathlib import Path

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from fjnowcast.models.components import (
    ASF,
    TSP,
    AdaLNGEGLUBlock,
    AffineLayerNorm,
    PredictionBranch,
    RMSNorm,
    SinusoidalTimeEncoding,
    WindowSelfAttention,
)
from fjnowcast.models.config import full_config, tiny_config
from fjnowcast.models.nowcast import FuXiNowcast


def _layer_norm_reference(
    values: torch.Tensor,
    weight: torch.Tensor | None = None,
    eps: float = 1e-6,
) -> torch.Tensor:
    mean = values.sum(dim=-1, keepdim=True) / values.shape[-1]
    centered = values - mean
    variance_biased = centered.square().sum(dim=-1, keepdim=True) / values.shape[-1]
    variance_unbiased = variance_biased * values.shape[-1] / (values.shape[-1] - 1)
    normalized = centered / torch.sqrt(variance_unbiased + eps)
    return normalized if weight is None else normalized * weight


def _rms_norm_reference(values: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    mean_square = values.square().sum(dim=-1, keepdim=True) / values.shape[-1]
    return values / torch.sqrt(mean_square + 1e-5) * weight


def _rope_reference(values: torch.Tensor) -> torch.Tensor:
    head_dim = values.shape[-1]
    pair_count = head_dim // 2
    indices = torch.arange(pair_count, dtype=values.dtype, device=values.device)
    inverse_frequencies = 1.0 / (10000.0 ** (2.0 * indices / head_dim))
    positions = torch.arange(values.shape[1], dtype=values.dtype, device=values.device)
    angles = torch.outer(positions, inverse_frequencies)
    cosine = torch.cos(angles).to(torch.bfloat16).to(torch.float32)[None, :, None, :]
    sine = torch.sin(angles).to(torch.bfloat16).to(torch.float32)[None, :, None, :]
    pairs = values.reshape(*values.shape[:-1], pair_count, 2)
    even = pairs[..., 0]
    odd = pairs[..., 1]
    rotated_even = even * cosine - odd * sine
    rotated_odd = even * sine + odd * cosine
    return torch.stack((rotated_even, rotated_odd), dim=-1).reshape(values.shape)


class _AttentionStub(nn.Module):
    def forward(self, values: torch.Tensor, height: int, width: int) -> torch.Tensor:
        return 0.5 * values + 2.0


class _MlpStub(nn.Module):
    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return -0.25 * values + 1.0


class _Passthrough(nn.Module):
    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return values


def test_config_values() -> None:
    assert full_config().attention_dim == 1008
    assert tiny_config().embed_dim == 128
    assert sum(len(layer.blocks) for layer in FuXiNowcast(tiny_config()).decoder.layers) == 24


def test_time_encodings_use_release_exponential_and_fourier_grids() -> None:
    value = torch.tensor([1.0], dtype=torch.float32)
    step = SinusoidalTimeEncoding(256)(value)
    last_frequency = 10000.0 ** (-127.0 / 128.0)
    assert torch.isclose(step[0, 127], torch.tensor(math.sin(last_frequency)))
    assert torch.isclose(step[0, 255], torch.tensor(math.cos(last_frequency)))

    quarter = torch.tensor([0.25], dtype=torch.float32)
    fourier = SinusoidalTimeEncoding(256, encoding="fourier")(quarter)
    torch.testing.assert_close(fourier[0, :2], torch.tensor([0.0, 1.0]))
    torch.testing.assert_close(fourier[0, 128:130], torch.tensor([1.0, 0.0]))

    model = FuXiNowcast(tiny_config())
    assert model.decoder.step_embed.encoding.encoding == "exponential"
    assert model.decoder.hour_embed.encoding.encoding == "fourier"
    assert model.decoder.doy_embed.encoding.encoding == "fourier"


def test_shared_time_bias_tracks_owner_after_parameter_conversion() -> None:
    future = torch.__future__
    old_flag = future.get_overwrite_module_params_on_conversion()
    try:
        future.set_overwrite_module_params_on_conversion(True)
        model = FuXiNowcast(tiny_config()).to(dtype=torch.float64)
    finally:
        future.set_overwrite_module_params_on_conversion(old_flag)

    owner = model.decoder.step_embed.mlp[2]
    with torch.no_grad():
        owner.bias.fill_(0.75)
    value = torch.tensor([0.25], dtype=torch.float64)
    expected = model.decoder.hour_embed.mlp(model.decoder.hour_embed.encoding(value)) + owner.bias
    actual = model.decoder.hour_embed(value, shared_bias_value=owner.bias)
    torch.testing.assert_close(actual, expected)
    assert not any("shared_bias" in key for key in model.state_dict())

    copied = copy.deepcopy(model)
    copied_owner = copied.decoder.step_embed.mlp[2]
    with torch.no_grad():
        owner.bias.fill_(0.25)
        copied_owner.bias.fill_(1.25)
    copied_actual = copied.decoder.hour_embed(
        value, shared_bias_value=copied_owner.bias
    )
    copied_expected = (
        copied.decoder.hour_embed.mlp(copied.decoder.hour_embed.encoding(value))
        + copied_owner.bias
    )
    torch.testing.assert_close(copied_actual, copied_expected)
    assert not torch.equal(copied_actual, model.decoder.hour_embed(value, shared_bias_value=owner.bias))


def test_affine_layer_norm_matches_unbiased_release_reference() -> None:
    torch.manual_seed(13)
    values = torch.randn(2, 3, 5, dtype=torch.float32, device="cpu")
    weight = torch.linspace(0.5, 1.5, 5)
    layer = AffineLayerNorm(5)
    with torch.no_grad():
        layer.weight.copy_(weight)
    assert layer.eps == 1e-6
    torch.testing.assert_close(layer(values), _layer_norm_reference(values, weight, eps=1e-6))


def test_rms_norm_matches_release_reference() -> None:
    torch.manual_seed(17)
    values = torch.randn(2, 3, 5, dtype=torch.float32, device="cpu")
    weight = torch.linspace(0.5, 1.5, 5)
    layer = RMSNorm(5)
    with torch.no_grad():
        layer.weight.copy_(weight)
    assert layer.eps == 1e-5
    torch.testing.assert_close(layer(values), _rms_norm_reference(values, weight))


def test_prediction_branch_uses_unbiased_layer_norm() -> None:
    torch.manual_seed(23)
    branch = PredictionBranch(embed_dim=4, output_channels=4, patch_size=2)
    with torch.no_grad():
        branch.linear.weight.copy_(torch.eye(4))
        branch.linear.bias.zero_()
        branch.adaln.scale_shift[1].weight.zero_()
        branch.adaln.scale_shift[1].bias.zero_()
    branch.deconv.deconv = _Passthrough()
    tokens = torch.randn(1, 4, 4, dtype=torch.float32, device="cpu")
    condition = torch.zeros(1, 4)
    expected = _layer_norm_reference(tokens).transpose(1, 2).reshape(1, 4, 2, 2)
    actual = branch(tokens, condition, height=2, width=2, output_size=2)
    torch.testing.assert_close(actual, expected)


def test_adaln_applies_scale_then_official_gates() -> None:
    torch.manual_seed(29)
    block = AdaLNGEGLUBlock(embed_dim=4, heads=2, head_dim=2, hidden_dim=6)
    block.attn = _AttentionStub()
    block.mlp = _MlpStub()
    gamma_attention = torch.tensor([0.5, 1.0, 1.5, 2.0])
    gamma_mlp = torch.tensor([2.0, 1.5, 1.0, 0.5])
    with torch.no_grad():
        block.norm1.weight.copy_(gamma_attention)
        block.norm2.weight.copy_(gamma_mlp)

    tokens = torch.randn(2, 4, 4, dtype=torch.float32, device="cpu")
    condition = torch.randn(2, 4, dtype=torch.float32, device="cpu")
    attn_scale, attn_gate, mlp_scale, mlp_gate = F.linear(
        F.silu(condition), block.adaln[1].weight, block.adaln[1].bias
    ).chunk(4, dim=-1)

    attention_input = _rms_norm_reference(tokens, gamma_attention) * (1.0 + attn_scale[:, None])
    after_attention = tokens + attn_gate[:, None] * _AttentionStub()(attention_input, 2, 2)
    mlp_input = _rms_norm_reference(after_attention, gamma_mlp) * (1.0 + mlp_scale[:, None])
    expected = after_attention + mlp_gate[:, None] * _MlpStub()(mlp_input)
    torch.testing.assert_close(block(tokens, condition, height=2, width=2), expected)


def test_window_attention_matches_even_odd_rope_reference_without_buffers() -> None:
    torch.manual_seed(31)
    attention = WindowSelfAttention(embed_dim=4, heads=2, head_dim=2, window_size=2)
    tokens = torch.randn(1, 16, 4, dtype=torch.float32, device="cpu")
    state_keys = set(attention.state_dict())

    q = _rope_reference(F.linear(tokens, attention.wq.weight).reshape(1, 16, 2, 2)).transpose(1, 2)
    k = _rope_reference(F.linear(tokens, attention.wk.weight).reshape(1, 16, 2, 2)).transpose(1, 2)
    v = F.linear(tokens, attention.wv.weight).reshape(1, 16, 2, 2).transpose(1, 2)
    scores = (q @ k.transpose(-2, -1)) / math.sqrt(attention.head_dim)
    attended = (scores.softmax(dim=-1) @ v).transpose(1, 2).reshape(1, 16, 4)
    expected = F.linear(attended, attention.wo.weight)

    actual = attention(tokens, height=4, width=4)
    torch.testing.assert_close(actual, expected)
    changed_tokens = tokens.clone()
    changed_tokens[:, -1] += 1.0
    changed = attention(changed_tokens, height=4, width=4)
    assert not torch.allclose(actual[:, 0], changed[:, 0])
    assert set(attention.state_dict()) == state_keys
    assert not any("rope" in key for key in state_keys)


def test_rope_matches_release_first_block_constant_16_and_17_values() -> None:
    """Compare rotations with sampled values from ONNX RoPE constant tables."""

    attention = WindowSelfAttention(embed_dim=42, heads=1, head_dim=42).cpu()
    values = torch.zeros(1, 8679, 1, 42, dtype=torch.float32, device="cpu")
    values[..., 0::2] = 1.0
    rotated = attention._apply_rope(values)
    # These positions/pairs were read from the first block's streamed
    # /attn/Constant_16_output_0 (cos) and Constant_17_output_0 (sin) tables.
    expected = torch.tensor(
        [
            [[1.0, 0.0], [1.0, 0.0], [1.0, 0.0], [1.0, 0.0], [1.0, 0.0]],
            [
                [0.5403023362159729, 0.8414709568023682],
                [0.7991318106651306, 0.6011558175086975],
                [0.9147303700447083, 0.40406477451324463],
                [0.964231014251709, 0.2650632858276367],
                [0.9850693941116333, 0.17215761542320251],
            ],
            [
                [-0.416146844625473, 0.9092974066734314],
                [0.2772233188152313, 0.9608055353164673],
                [0.6734632849693298, 0.7392206192016602],
                [0.8594828844070435, 0.5111644864082336],
                [0.9407235383987427, 0.33917441964149475],
            ],
        ],
        dtype=torch.float32,
        device="cpu",
    ).to(torch.bfloat16).to(torch.float32)
    actual = rotated[0, :3, 0, :10].reshape(3, 5, 2)
    high_indices = torch.arange(5, dtype=torch.float32)
    high_angles = 8678.0 / (10000.0 ** (2.0 * high_indices / 42))
    high_position_expected = torch.stack(
        (high_angles.cos(), high_angles.sin()), dim=-1
    ).to(torch.bfloat16).to(torch.float32)
    assert torch.equal(actual, expected)
    assert torch.equal(rotated[0, 8678, 0, :10].reshape(5, 2), high_position_expected)
    assert rotated.dtype == values.dtype
    assert rotated.device == values.device


def test_rope_bfloat16_tables_support_long_sequence_and_backward() -> None:
    torch.manual_seed(20261203)
    attention = WindowSelfAttention(embed_dim=42, heads=1, head_dim=42).cpu()
    values = torch.randn(1, 9216, 1, 42, dtype=torch.float32, device="cpu", requires_grad=True)
    rotated = attention._apply_rope(values)

    indices = torch.arange(21, dtype=torch.float32)
    inverse_frequencies = 1.0 / (10000.0 ** (2.0 * indices / 42))
    positions = torch.arange(9216, dtype=torch.float32)
    angles = positions[:, None] * inverse_frequencies[None, :]
    cosine = angles.cos().to(torch.bfloat16).to(torch.float32)
    sine = angles.sin().to(torch.bfloat16).to(torch.float32)
    pairs = values.reshape(1, 9216, 1, 21, 2)
    expected = torch.stack(
        (
            pairs[..., 0] * cosine[None, :, None, :] - pairs[..., 1] * sine[None, :, None, :],
            pairs[..., 0] * sine[None, :, None, :] + pairs[..., 1] * cosine[None, :, None, :],
        ),
        dim=-1,
    ).reshape_as(values)
    assert torch.equal(rotated, expected)
    assert torch.equal(attention._rope_cosine, cosine[None, :, None, :])
    assert torch.equal(attention._rope_sine, sine[None, :, None, :])
    assert not any("rope" in key for key in attention.state_dict())
    rotated.square().mean().backward()
    assert values.grad is not None and torch.isfinite(values.grad).all()


@pytest.mark.parametrize("sequence_length,head_dim", [(1, 2), (3, 8), (17, 42)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.bfloat16])
def test_rope_supports_tiny_shapes_and_input_dtypes(
    sequence_length: int, head_dim: int, dtype: torch.dtype
) -> None:
    torch.manual_seed(20261204)
    attention = WindowSelfAttention(embed_dim=head_dim, heads=1, head_dim=head_dim).cpu()
    values = torch.randn(2, sequence_length, 1, head_dim, dtype=dtype, device="cpu")
    result = attention._apply_rope(values)
    assert result.shape == values.shape
    assert result.dtype == dtype
    assert result.device == values.device
    assert torch.isfinite(result).all()
    assert attention._rope_cosine.shape == (1, sequence_length, 1, head_dim // 2)


def test_rope_cache_survives_copy_and_module_dtype_conversion() -> None:
    torch.manual_seed(20261205)
    attention = WindowSelfAttention(embed_dim=4, heads=1, head_dim=4).cpu()
    values = torch.randn(1, 5, 1, 4)
    original = attention._apply_rope(values)
    converted = copy.deepcopy(attention).to(dtype=torch.float64)
    converted_result = converted._apply_rope(values.to(torch.float64)).float()
    torch.testing.assert_close(converted_result, original, rtol=1e-6, atol=1e-7)
    assert not any("rope" in key for key in converted.state_dict())


def test_rope_cache_inference_then_training_and_half_conversion() -> None:
    torch.manual_seed(20261203)
    values = torch.randn(1, 9216, 1, 42)
    attention = WindowSelfAttention(embed_dim=42, heads=1, head_dim=42).cpu()
    with torch.inference_mode():
        first = attention._apply_rope(values)
    cache_snapshot = attention._rope_cosine.clone()
    trainable_values = values.clone().requires_grad_(True)
    attention._apply_rope(trainable_values).sum().backward()
    assert trainable_values.grad is not None
    assert torch.equal(attention._rope_cosine, cache_snapshot)
    assert first.shape == values.shape

    before_conversion = attention._apply_rope(values)
    attention.half().float()
    after_conversion = attention._apply_rope(values)
    assert torch.equal(after_conversion, before_conversion)


def test_rope_matches_release_first_block_onnx_subgraph() -> None:
    reference_path = Path(__file__).parents[2] / "references/FuXi_Nowcast_v2/running_data/model.onnx"
    if not reference_path.is_file():
        pytest.skip("published ONNX reference is not available")
    onnx = pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    from onnx import TensorProto, helper

    release_model = onnx.load(str(reference_path), load_external_data=False)
    rope_nodes = [
        node
        for node in release_model.graph.node
        if node.name.startswith("n00") and 267 <= int(node.name[1:]) <= 364
    ]
    assert [node.name for node in rope_nodes] == [
        f"n{index:05d}" for index in range(267, 365)
    ]
    inputs = [
        helper.make_tensor_value_info(name, TensorProto.FLOAT, [1, 9216, 1, 42])
        for name in ("v00536", "v00537")
    ]
    outputs = [
        helper.make_tensor_value_info(name, TensorProto.FLOAT, [1, 9216, 1, 42])
        for name in ("v00625", "v00638")
    ]
    graph = helper.make_graph(rope_nodes, "release_first_block_rope", inputs, outputs)
    subgraph = helper.make_model(
        graph,
        opset_imports=release_model.opset_import,
        ir_version=release_model.ir_version,
    )
    session_options = ort.SessionOptions()
    session_options.intra_op_num_threads = 1
    session_options.inter_op_num_threads = 1
    session_options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    session_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    session = ort.InferenceSession(
        subgraph.SerializeToString(),
        sess_options=session_options,
        providers=["CPUExecutionProvider"],
    )

    torch.manual_seed(20261203)
    q = torch.randn(1, 9216, 1, 42, dtype=torch.float32, device="cpu")
    k = torch.randn(1, 9216, 1, 42, dtype=torch.float32, device="cpu")
    onnx_q, onnx_k = session.run(
        None,
        {"v00536": q.numpy(), "v00537": k.numpy()},
    )
    attention = WindowSelfAttention(embed_dim=42, heads=1, head_dim=42).cpu()
    assert torch.equal(attention._apply_rope(q), torch.from_numpy(onnx_q))
    assert torch.equal(attention._apply_rope(k), torch.from_numpy(onnx_k))


def test_window_attention_scales_q_and_k_before_matmul() -> None:
    torch.manual_seed(20261127)
    attention = WindowSelfAttention(embed_dim=10, heads=3, head_dim=42)
    tokens = torch.randn(2, 16, 10, dtype=torch.float32)
    batch, length, _ = tokens.shape

    q_scaled, k_scaled, value = attention._prepare_qkv(tokens)
    q_raw = _rope_reference(
        F.linear(tokens, attention.wq.weight).reshape(
            batch,
            length,
            attention.heads,
            attention.head_dim,
        )
    ).transpose(1, 2)
    k_raw = _rope_reference(
        F.linear(tokens, attention.wk.weight).reshape(
            batch,
            length,
            attention.heads,
            attention.head_dim,
        )
    ).transpose(1, 2)
    value_expected = F.linear(tokens, attention.wv.weight).reshape(
        batch,
        length,
        attention.heads,
        attention.head_dim,
    ).transpose(1, 2)
    dimension = tokens.new_tensor(float(attention.head_dim))
    scaling = torch.sqrt(1.0 / torch.sqrt(dimension))

    expected_shape = (batch, attention.heads, length, attention.head_dim)
    assert q_scaled.shape == expected_shape
    assert k_scaled.shape == expected_shape
    assert value.shape == expected_shape
    torch.testing.assert_close(q_scaled, q_raw * scaling)
    torch.testing.assert_close(k_scaled, k_raw * scaling)
    torch.testing.assert_close(value, value_expected)

    q_norm = torch.linalg.vector_norm(q_scaled)
    k_norm = torch.linalg.vector_norm(k_scaled)
    assert torch.allclose(q_norm, torch.linalg.vector_norm(q_raw) * scaling)
    assert torch.allclose(k_norm, torch.linalg.vector_norm(k_raw) * scaling)
    assert not torch.equal(q_scaled, q_raw)
    assert not torch.equal(k_scaled, k_raw)

    pre_scaled_attention = (q_scaled @ k_scaled.transpose(-2, -1)).softmax(dim=-1) @ value
    post_scaled_scores = (q_raw @ k_raw.transpose(-2, -1)) * torch.rsqrt(dimension)
    post_scaled_attention = post_scaled_scores.softmax(dim=-1) @ value_expected
    torch.testing.assert_close(
        pre_scaled_attention,
        post_scaled_attention,
        rtol=1e-5,
        atol=1e-6,
    )


def test_window_attention_rejects_odd_rope_head_dimension() -> None:
    with pytest.raises(ValueError, match="head_dim must be even"):
        WindowSelfAttention(embed_dim=4, heads=2, head_dim=3)


def test_tsp_threshold_and_boundary() -> None:
    tsp = TSP()
    fields = torch.zeros(1, 8, 17, 17)
    fields[:, 4, 0, 0] = 0.31
    pooled = tsp(fields)
    assert pooled[:, 0].sum() > 0
    assert pooled.shape == (1, 4, 17, 17)


def test_asf_sigmoid_lerp_and_gradient() -> None:
    fusion = ASF()
    previous = torch.zeros(1, 8, 2, 2)
    current = torch.ones_like(previous)
    output = fusion(previous, current)
    assert output[:, :4].mean() > 0.99
    assert torch.isfinite(torch.autograd.grad(output.sum(), fusion.raw_alpha)[0]).all()


def test_tiny_forward_aux_is_optional() -> None:
    model = FuXiNowcast(tiny_config())
    history = torch.randn(2, 3, 78, 64, 64)
    conditions = [torch.zeros(2, dtype=torch.float32) for _ in range(3)]
    output = model(history, *conditions)
    assert output.prediction.shape == (2, 1, 8, 64, 64)
    assert output.next_history.shape == (2, 3, 8, 64, 64)
    assert output.tp_logits is None
    auxiliary = model(history, *conditions, return_aux=True)
    assert auxiliary.tp_logits is not None
    assert auxiliary.tp_logits.shape == (2, 11, 64, 64)


def test_decoder_has_one_terminal_patch_residual_head_and_fusion() -> None:
    torch.manual_seed(20261202)
    model = FuXiNowcast(tiny_config()).eval()
    history = torch.randn(1, 3, 78, 64, 64)
    conditions = [torch.zeros(1, dtype=torch.float32) for _ in range(3)]
    capture: dict[str, torch.Tensor] = {}
    with torch.inference_mode():
        model(history, *conditions, capture=capture)

    assert len(model.decoder.pred_layer) == 1
    assert len(model.decoder.alpha_layer) == 1
    assert model.decoder.alpha_layer[0].dtype == torch.float32
    assert "decoder.final_residual" in capture
    assert "stage.0.feature" not in capture
    assert capture["block.3.5.output"].shape == capture["decoder.final_residual"].shape


def test_alpha_parameter_uses_float32_independent_of_default_dtype() -> None:
    original_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        model = FuXiNowcast(tiny_config())
    finally:
        torch.set_default_dtype(original_dtype)
    assert model.decoder.alpha_layer[0].dtype == torch.float32


def test_local_normalization_zeroes_nan_clips_infinities_and_returns_clean_history() -> None:
    model = FuXiNowcast(tiny_config()).eval()
    model.mean.zero_()
    model.std.fill_(1.0)
    history = torch.zeros(1, 3, 78, 64, 64)
    history[0, 0, 70, 0, 0] = float("inf")
    history[0, 1, 70, 0, 0] = float("nan")
    history[0, 2, 70, 0, 0] = float("-inf")
    conditions = [torch.zeros(1, dtype=torch.float32) for _ in range(3)]
    capture: dict[str, torch.Tensor] = {}
    with torch.inference_mode():
        output = model(history, *conditions, capture=capture)

    normalized = capture["normalized.last_local"]
    assert torch.isclose(normalized[0, 0, 0, 0], torch.tensor(-3.3895314e38))
    assert output.next_history[0, 0, 0, 0, 0].item() == 0.0
    assert torch.isclose(output.next_history[0, 1, 0, 0, 0], torch.tensor(-3.3895314e38))


def test_tsp_sanitizes_every_history_frame_before_patch_embedding() -> None:
    torch.manual_seed(20261127)
    model = FuXiNowcast(tiny_config()).eval()
    model.mean.zero_()
    model.std.fill_(1.0)

    history = torch.zeros(1, 3, 78, 64, 64)
    history[:, :, :70] = torch.randn(1, 3, 70, 64, 64)
    history[:, :, 70:74] = torch.randn(1, 3, 4, 64, 64)
    frame_origins = ((12, 12), (28, 28), (44, 44))
    for frame, (row, column) in enumerate(frame_origins):
        for channel, threshold in enumerate(TSP.thresholds):
            history[:, frame, 74 + channel, row : row + 5, column : column + 5] = (
                threshold + 0.2 + 0.03 * frame + 0.01 * channel
            )
    assert not torch.equal(history[:, 0, 74:78], history[:, 1, 74:78])

    conditions = [torch.zeros(1, dtype=torch.float32) for _ in range(3)]
    capture: dict[str, torch.Tensor] = {}
    with torch.inference_mode():
        output = model(history, *conditions, capture=capture)

    normalized_local = model._normalize_local(history[:, :, 70:])
    expected_tsp = torch.cat(
        [model.decoder.tsp(normalized_local[:, frame]) for frame in range(3)],
        dim=0,
    )
    assert capture["tsp.output"].shape == (3, 4, 64, 64)
    torch.testing.assert_close(capture["tsp.output"], expected_tsp)

    sanitized = capture["history.sanitized"]
    assert sanitized.shape == (1, 3, 78, 64, 64)
    torch.testing.assert_close(sanitized[:, :, :70], history[:, :, :70])
    torch.testing.assert_close(sanitized[:, :, 70:74], normalized_local[:, :, :4])
    torch.testing.assert_close(
        sanitized[:, :, 74:78],
        expected_tsp.reshape(1, 3, 4, 64, 64),
    )
    assert not torch.equal(sanitized[:, 0, 74:78], normalized_local[:, 0, 4:8])
    assert not torch.equal(sanitized[:, 1, 74:78], normalized_local[:, 1, 4:8])
    torch.testing.assert_close(
        capture["normalized.last_local"],
        normalized_local[:, -1],
    )
    sanitized_local_history = capture["history.sanitized"].reshape(1, 3, 78, 64, 64)[
        :, -2:, 70:78
    ]
    torch.testing.assert_close(output.next_history[:, :2], sanitized_local_history)


@pytest.mark.parametrize(
    "local_shape",
    [
        (1, 2, 8, 64, 64),
        (1, 3, 7, 64, 64),
        (1, 3, 8, 63, 64),
        (1, 3, 8, 64, 63),
    ],
)
def test_decoder_rejects_invalid_local_history_shape(
    local_shape: tuple[int, int, int, int, int],
) -> None:
    model = FuXiNowcast(tiny_config()).eval()
    network_history = torch.zeros(1, 3, 78, 64, 64)
    local_history = torch.zeros(local_shape)
    static_fields = torch.zeros(1, 2, 64, 64)
    condition = torch.zeros(1)

    with pytest.raises(ValueError, match=r"local_history must have shape \[B,3,8,64,64\]"):
        model.decoder(
            network_history,
            local_history,
            static_fields,
            condition,
            condition,
            condition,
            output_size=64,
        )


def test_prediction_heads_split_channels_not_spatial_grid() -> None:
    model = FuXiNowcast(tiny_config())
    head = model.decoder.pred_layer[0]
    assert head.upper_head.deconv.deconv.out_channels == 4
    assert head.lower_head.deconv.deconv.out_channels == 4
    tokens = torch.zeros(1, 8 * 8, model.config.embed_dim)
    condition = torch.zeros(1, model.config.embed_dim)
    output = head(tokens, condition, 8, 8, 64)
    assert output.shape == (1, 8, 64, 64)


def test_model_normalizes_local_inputs_and_returns_physical_outputs() -> None:
    model = FuXiNowcast(tiny_config())
    for parameter in model.parameters():
        parameter.data.zero_()
    history = torch.zeros(1, 3, 78, 64, 64)
    history[:, -1, 70:] = model.local_mean[0, 0] + model.local_scale[0, 0]
    conditions = [torch.zeros(1, dtype=torch.float32) for _ in range(3)]
    output = model(history, *conditions)
    gate = model.decoder.alpha_layer[0].sigmoid().reshape(1, 8, 1, 1)
    expected = model.local_mean[0, 0] + model.local_scale[0, 0] * (1.0 - gate)
    assert torch.allclose(output.prediction[:, 0], expected, atol=1e-5)
    assert torch.allclose(output.next_history[:, -1], output.prediction[:, 0])


def test_model_rejects_wrong_shape() -> None:
    model = FuXiNowcast(tiny_config())
    with pytest.raises(ValueError):
        model(torch.zeros(1, 3, 78, 32, 32), *(torch.zeros(1) for _ in range(3)))
