"""Independent checks for the reconstructed model/ONNX structural contract."""

from pathlib import Path

import pytest
import torch

from fjnowcast.models import FuXiNowcast, tiny_config
from fjnowcast.models.components import TSP
from fjnowcast.onnx_tools import inspect_onnx, run_alignment

RELEASE_MODEL = Path("references/FuXi_Nowcast_v2/running_data/model.onnx")


def test_tsp_uses_strict_release_greater_thresholds() -> None:
    tsp = TSP()
    expected_thresholds = (0.30857143, 0.27, 0.5714285969734192, 0.05)
    fields = torch.zeros(1, 8, 17, 17)
    thresholds = fields.new_tensor(expected_thresholds)
    assert TSP.thresholds == expected_thresholds
    for channel, threshold in enumerate(thresholds):
        fields[:, 4 + channel, 4, 4] = threshold
        fields[:, 4 + channel, 4, 10] = threshold + 0.5

    selected = fields[:, 4:8]
    kernel_axis = torch.arange(15, dtype=fields.dtype) - 7
    distances = torch.sqrt(kernel_axis[:, None].square() + kernel_axis[None, :].square())
    kernel = (1.0 / (1.0 + distances))[None, None].expand(4, 1, 15, 15)

    def reference(inclusive: bool) -> torch.Tensor:
        threshold_values = thresholds.reshape(1, 4, 1, 1)
        active_mask = selected >= threshold_values if inclusive else selected > threshold_values
        active = torch.where(active_mask, selected, torch.zeros_like(selected))
        response = torch.nn.functional.conv2d(active, kernel, padding=7, groups=4)
        weight = response / (response.amax(dim=(-2, -1), keepdim=True) + 1e-6)
        maximum = selected.amax(dim=(-2, -1), keepdim=True)
        return selected * (1.0 - weight) + maximum * weight

    actual = tsp(fields)
    torch.testing.assert_close(actual, reference(inclusive=False))
    assert not torch.equal(actual, reference(inclusive=True))


def test_tiny_state_dict_has_release_module_names() -> None:
    model = FuXiNowcast(tiny_config())
    state = model.state_dict()
    assert model.const.dtype == torch.float32
    assert state["const"].shape == (1, 2, 64, 64)
    assert state["decoder.patch_embed.input_proj.weight"].shape[1] == 234
    assert state["decoder.const_embed.proj.weight"].shape[1] == 2
    assert "decoder.layers.0.blocks.0.attn.wq.weight" in state
    assert "decoder.layers.0.blocks.0.attn.wk.weight" in state
    assert "decoder.layers.0.blocks.0.attn.wv.weight" in state
    assert "decoder.layers.0.blocks.0.attn.qkv.weight" not in state
    assert "decoder.layers.0.blocks.0.norm1.weight" in state
    assert "decoder.layers.0.blocks.0.norm1.bias" not in state
    assert "decoder.pred_layer.0.upper_head.adaln.scale_shift.1.weight" in state
    assert "decoder.pred_layer.0.lower_head.adaln.scale_shift.1.weight" in state


@pytest.mark.skipif(not RELEASE_MODEL.exists(), reason="published ONNX reference is not available")
def test_release_metadata_is_read_without_loading_raw_weights() -> None:
    inspection = inspect_onnx(RELEASE_MODEL)
    assert inspection.ir_version == 8
    assert inspection.opset == 17
    assert [(item.name, item.shape) for item in inspection.inputs] == [
        ("input", (1, 3, 78, 768, 768)),
        ("step", (1,)),
        ("hour", (1,)),
        ("doy", (1,)),
    ]
    assert [(item.name, item.shape) for item in inspection.outputs] == [
        ("forecast", ("Addforecast_dim_0", 1, "Addforecast_dim_2", 768, 768)),
        ("history", (1, 3, 8, 768, 768)),
    ]
    assert len(inspection.initializers) == 285
    initializers = {item.name: item for item in inspection.initializers}
    assert initializers["v00000"].shape == (1, 2, 768, 768)
    assert initializers["v00003"].shape == (1024, 234, 8, 8)
    assert initializers["v00006"].shape == (1024, 2, 8, 8)
    assert initializers["v00009"].shape == (1024, 256)
    assert initializers["v00118"].shape == (1024, 4, 11, 11)
    assert initializers["v00123"].shape == (1024, 4, 11, 11)


def test_alignment_rejects_empty_inputs_before_optional_runtime_skip(tmp_path: Path) -> None:
    model = FuXiNowcast(tiny_config())
    with pytest.raises(ValueError, match="alignment inputs"):
        run_alignment(model, tmp_path / "fake.onnx", {})

