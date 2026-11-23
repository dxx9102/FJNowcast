"""Independent checks for the reconstructed model/ONNX structural contract."""

from pathlib import Path

import pytest
import torch

from fjnowcast.models import FuXiNowcast, tiny_config
from fjnowcast.models.components import TSP
from fjnowcast.onnx_tools import inspect_onnx, run_alignment

RELEASE_MODEL = Path("references/FuXi_Nowcast_model/model_code/model.onnx")


def test_tsp_uses_strict_release_greater_thresholds() -> None:
    tsp = TSP()
    fields = torch.zeros(1, 8, 17, 17)
    for output_channel, (input_channel, threshold) in enumerate(zip(TSP.channel_indices, TSP.thresholds)):
        fields[:, input_channel, 8, 8] = threshold
        assert tsp(fields)[:, output_channel].sum() == 0
        fields[:, input_channel, 8, 8] = torch.nextafter(
            torch.tensor(threshold, dtype=fields.dtype), torch.tensor(float("inf"))
        )
        assert tsp(fields)[:, output_channel].sum() > 0


def test_tiny_state_dict_has_release_module_names() -> None:
    model = FuXiNowcast(tiny_config())
    state = model.state_dict()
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
        ("input", ("batch_size", 3, 78, 768, 768)),
        ("step", ("batch_size",)),
        ("hour", ("batch_size",)),
        ("doy", ("batch_size",)),
    ]
    assert len(inspection.initializers) == 311
    initializers = {item.name: item for item in inspection.initializers}
    assert initializers["const"].shape == (1, 2, 768, 768)
    assert initializers["decoder.patch_embed.input_proj.weight"].shape == (1024, 234, 8, 8)
    assert initializers["decoder.const_embed.proj.weight"].shape == (1024, 2, 8, 8)
    assert initializers["decoder.layers.0.blocks.0.attn.wq.weight"].shape == (1008, 1024)
    assert initializers["decoder.pred_layer.3.upper_head.deconv.deconv.weight"].shape == (1024, 4, 11, 11)
    assert initializers["decoder.pred_layer.3.lower_head.deconv.deconv.weight"].shape == (1024, 4, 11, 11)


def test_alignment_rejects_empty_inputs_before_optional_runtime_skip(tmp_path: Path) -> None:
    model = FuXiNowcast(tiny_config())
    with pytest.raises(ValueError, match="alignment inputs"):
        run_alignment(model, tmp_path / "fake.onnx", {})

