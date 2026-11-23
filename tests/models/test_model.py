import pytest
import torch

from fjnowcast.models.components import ASF, TSP
from fjnowcast.models.config import full_config, tiny_config
from fjnowcast.models.nowcast import FuXiNowcast


def test_config_values() -> None:
    assert full_config().attention_dim == 1008
    assert tiny_config().embed_dim == 128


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


def test_tsp_sanitizes_last_history_frame_before_patch_embedding() -> None:
    model = FuXiNowcast(tiny_config()).eval()
    captured: list[torch.Tensor] = []
    handle = model.decoder.patch_embed.register_forward_pre_hook(
        lambda _module, inputs: captured.append(inputs[0].detach().clone())
    )
    try:
        below = torch.zeros(1, 3, 78, 64, 64)
        above = below.clone()
        above[:, -1, 74, 32, 32] = (
            TSP.thresholds[0] * model.local_scale[0, 0, 4] + 1.0e-3
        )
        conditions = [torch.zeros(1, dtype=torch.float32) for _ in range(3)]
        model(below, *conditions)
        model(above, *conditions)
    finally:
        handle.remove()
    assert len(captured) == 2
    # The flattened patch input contains the last-frame local channels at
    # offsets 2*78 + 70:78; TSP channel 0 maps to local channel ws (index 74).
    assert not torch.equal(captured[0][:, 2 * 78 + 74], captured[1][:, 2 * 78 + 74])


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
    expected = model.local_mean[0, 0] + model.local_scale[0, 0] / 16
    assert torch.allclose(output.prediction[:, 0], expected, atol=1e-5)
    assert torch.allclose(output.next_history[:, -1], output.prediction[:, 0])


def test_model_rejects_wrong_shape() -> None:
    model = FuXiNowcast(tiny_config())
    with pytest.raises(ValueError):
        model(torch.zeros(1, 3, 78, 32, 32), *(torch.zeros(1) for _ in range(3)))
