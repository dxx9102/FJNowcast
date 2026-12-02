from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
import torch

from fjnowcast.data.manifest import LOCAL_CHANNELS, ChannelManifest, inspect_sample_channels
from fjnowcast.data.normalization import AtmosphereNormalizer, LocalNormalizer
from fjnowcast.data.sampling import (
    WindowSampler,
    build_sample_index,
    build_sample_index_from_frame_reader,
    build_sample_index_from_reader,
    frame_indices_for_rank,
    reassemble_frame_flags,
)
from fjnowcast.data.schema import NowcastBatch
from fjnowcast.data.store import validate_standard_store
from fjnowcast.data.synthetic import make_synthetic_store, sample_synthetic_batch
from fjnowcast.data.zarr import _channel_coordinate, _validate_coordinates


def _channels() -> list[str]:
    return [f"atmosphere_{index:02d}" for index in range(70)] + list(LOCAL_CHANNELS)


def test_manifest_removes_local_channels_and_rejects_missing() -> None:
    manifest = inspect_sample_channels(_channels())
    assert manifest.channels == tuple(f"atmosphere_{index:02d}" for index in range(70))
    with pytest.raises(ValueError, match="missing"):
        inspect_sample_channels(_channels()[:-1])


def test_manifest_reorders_exact_channels() -> None:
    names = _channels()
    manifest = ChannelManifest(tuple(names[:70]))
    values = torch.arange(78).reshape(1, 78, 1, 1)
    reordered = manifest.reorder(values, list(reversed(names)))
    assert reordered[0, 0, 0, 0].item() == 77
    assert reordered.shape[1] == 78


def test_manifest_preserves_atmosphere_names_that_overlap_local_channels() -> None:
    atmosphere = [f"atmosphere_{index:02d}" for index in range(66)] + ["t2m", "u10m", "v10m", "tp"]
    names = atmosphere + list(LOCAL_CHANNELS)
    manifest = inspect_sample_channels(names)
    assert manifest.channels == tuple(atmosphere)

    values = torch.arange(78).reshape(1, 78, 1, 1)
    reordered = manifest.reorder(values, names)
    assert reordered[0, 66, 0, 0].item() == 66
    assert reordered[0, 70, 0, 0].item() == 70

    with pytest.raises(ValueError, match="place the eight local channels"):
        inspect_sample_channels(atmosphere + list(reversed(LOCAL_CHANNELS)))


def test_root_combined_channel_coordinate_splits_by_position() -> None:
    from types import SimpleNamespace

    atmosphere = [f"atmosphere_{index:02d}" for index in range(66)] + ["t2m", "u10m", "v10m", "tp"]
    merged = atmosphere + list(LOCAL_CHANNELS)
    group = SimpleNamespace(attrs={})
    array = SimpleNamespace(attrs={"channel": merged})
    assert _channel_coordinate(group, array, ("channels",), expected_length=70) == tuple(atmosphere)
    assert _channel_coordinate(group, array, ("channels",), expected_length=8) == LOCAL_CHANNELS


def test_normalization_masks_nonfinite_and_roundtrips_local() -> None:
    values = torch.tensor([[[[293.404083, float("nan")]], [[76.365128, float("inf")]], [[0.0, 1.0]], [[0.0, 1.0]], [[0.0, 2.0]], [[0.0, 2.0]], [[0.0, 2.0]], [[0.0, 2.0]]]])
    normalizer = LocalNormalizer()
    normalized, valid = normalizer.normalize_with_mask(values)
    assert valid[:, 0, 0, 1].item() is False
    assert normalized.isfinite().all()
    restored = normalizer.denormalize(normalized)
    assert torch.allclose(restored[:, :, :, :1], values[:, :, :, :1], atol=1e-5)


def test_atmosphere_tp_uses_log1p() -> None:
    channels = tuple(f"channel_{index}" for index in range(70))
    channels = channels[:-1] + ("tp",)
    normalizer = AtmosphereNormalizer([0.0] * 70, [1.0] * 70, channels)
    values = torch.zeros(1, 70, 1, 1)
    values[:, -1] = 3.0
    normalized = normalizer.normalize(values)
    assert torch.allclose(normalized[:, -1], torch.log1p(torch.tensor(3.0)))
    assert torch.allclose(normalizer.denormalize(normalized)[:, -1], values[:, -1])


def test_atmosphere_tp_matches_graph_float64_log_nan_inf_and_clip() -> None:
    channels = tuple(f"channel_{index}" for index in range(70))[:-1] + ("tp",)
    normalizer = AtmosphereNormalizer([0.0] * 70, [1.0] * 70, channels)
    values = torch.zeros((1, 70, 1, 5), dtype=torch.float32)
    values[:, -1] = torch.tensor([-1.0, 0.001, float("nan"), float("inf"), float("-inf")])
    values[:, 0, :, 2] = float("nan")
    values[:, 1, :, 2] = float("inf")
    normalized, valid = normalizer.normalize_with_mask(values)
    expected_log = torch.log(torch.tensor(1.001, dtype=torch.float64)).float()
    torch.testing.assert_close(normalized[0, -1, 0], torch.tensor([0.0, expected_log, 0.0, 3.3895314e38, 0.0]))
    assert normalized[0, 0, 0, 2] == 0
    assert normalized[0, 1, 0, 2] == torch.tensor(3.3895314e38)
    assert not valid[0, -1, 0, 2]
    assert not valid[0, -1, 0, 3]


def test_atmosphere_normalizer_loads_named_onnx_statistics(monkeypatch: pytest.MonkeyPatch) -> None:
    import fjnowcast.data.normalization as normalization_module

    calls = []
    mean = torch.arange(78, dtype=torch.float32).reshape(1, 1, 78, 1, 1)
    scale = torch.ones_like(mean) * 2

    def extract(path, names):
        calls.append((path, tuple(names)))
        return {"v96583": mean.numpy(), "v96585": scale.numpy()}

    monkeypatch.setattr(normalization_module, "extract_named_initializers", extract)
    channels = tuple(f"atmosphere_{index}" for index in range(70))
    normalizer = AtmosphereNormalizer.from_onnx("release.onnx", channels)

    assert calls == [("release.onnx", ("v96583", "v96585"))]
    assert normalizer.mean == tuple(float(index) for index in range(70))
    assert normalizer.scale == (2.0,) * 70


def test_train_normalization_onnx_path_is_exclusive(monkeypatch: pytest.MonkeyPatch) -> None:
    import fjnowcast.data.normalization as normalization_module
    from fjnowcast.data.manifest import ChannelManifest
    from fjnowcast.train import _atmosphere_normalizer

    manifest_path = Path(__file__).resolve().parents[2] / "configs/data/atmosphere_manifest.json"
    manifest = ChannelManifest.load(manifest_path)
    monkeypatch.setattr(
        normalization_module,
        "extract_named_initializers",
        lambda *_args: {"v96583": torch.zeros(78).numpy(), "v96585": torch.ones(78).numpy()},
    )
    with pytest.raises(ValueError, match="mutually exclusive"):
        _atmosphere_normalizer(
            {"normalization": {"onnx_path": "model.onnx", "atmosphere_mean": [0.0] * 70}},
            manifest=manifest,
            config_path=manifest_path,
        )


def test_synthetic_batch_contract_and_determinism() -> None:
    first = sample_synthetic_batch(make_synthetic_store(time_steps=20, spatial_size=8), window_start=0, step=0)
    second = sample_synthetic_batch(make_synthetic_store(time_steps=20, spatial_size=8), window_start=0, step=0)
    assert isinstance(first, NowcastBatch)
    assert torch.equal(first.history, second.history)
    assert first.history.shape == (1, 3, 78, 8, 8)
    assert first.target.shape == (1, 1, 8, 8, 8)


def test_synthetic_conditions_use_latest_history_across_year_boundary() -> None:
    start = datetime(2023, 12, 31, 21, tzinfo=timezone.utc)
    batch = sample_synthetic_batch(make_synthetic_store(time_steps=20, spatial_size=8, start=start), step=0)
    assert batch.hour.item() == pytest.approx(23 / 24)
    assert batch.doy.item() == pytest.approx(365 / 365)


def test_batch_accepts_spatial_valid_mask() -> None:
    batch = sample_synthetic_batch(make_synthetic_store(time_steps=20, spatial_size=8), step=0)
    batch.valid_mask = torch.ones(1, 8, 8, dtype=torch.bool)
    batch.validate()


def test_paper_like_index_is_reproducible() -> None:
    ids = [str(index) for index in range(10)]
    windows = [torch.zeros(8, 4, 4) for _ in ids]
    windows[0][6] = 50
    first = build_sample_index(ids, windows, seed=2026)
    second = build_sample_index(ids, windows, seed=2026)
    assert first == second
    assert "0" in first.sample_ids


def test_paper_like_index_reader_does_not_require_all_windows_in_memory() -> None:
    reads: list[int] = []

    def read(index: int) -> torch.Tensor:
        reads.append(index)
        window = torch.zeros(8, 2, 2)
        if index == 1:
            window[6] = 50
        return window

    result = build_sample_index_from_reader(["0", "1", "2"], read, target_fraction=0.5)
    assert result.sample_ids == ("1", "2")
    assert reads == [0, 1, 2]


def test_paper_like_reader_checks_every_frame_in_training_window() -> None:
    def read(index: int):
        for frame in range(15):
            window = torch.zeros(8, 2, 2)
            if index == 1 and frame == 14:
                window[6] = 50
            yield window

    result = build_sample_index_from_reader(["0", "1", "2"], read, target_fraction=0.5)
    assert "1" in result.sample_ids


def test_frame_reader_scans_each_source_frame_once_for_overlapping_windows() -> None:
    reads: list[int] = []

    def read_frame(index: int) -> torch.Tensor:
        reads.append(index)
        frame = torch.zeros(8, 2, 2)
        if index == 4:
            frame[6] = 50
        return frame

    result = build_sample_index_from_frame_reader(
        ["0", "1", "2"], read_frame, frame_count=17, target_fraction=0.5
    )
    assert "0" in result.sample_ids
    assert reads == list(range(17))


def test_distributed_frame_shards_cover_source_once_and_reassemble_flags() -> None:
    shards = [frame_indices_for_rank(11, rank, 3) for rank in range(3)]
    assert len(set().union(*map(set, shards))) == 11
    assert sum(map(len, shards)) == 11
    assert reassemble_frame_flags(4, [{0: False, 2: True}, {1: False, 3: True}]) == (
        False,
        False,
        True,
        True,
    )
    with pytest.raises(ValueError, match="overlapping"):
        reassemble_frame_flags(2, [{0: True}, {0: False, 1: True}])


def test_window_sampler_pads_non_divisible_ddp_lengths() -> None:
    samplers = [WindowSampler(15, rank=rank, world_size=2, shuffle=False) for rank in range(2)]
    assert [len(sampler) for sampler in samplers] == [8, 8]
    assert set(samplers[0].indices) | set(samplers[1].indices) == set(range(15))
    state = samplers[1].state_dict()
    restored = WindowSampler(15, rank=1, world_size=2, shuffle=False)
    restored.load_state_dict(state)
    assert restored.indices == samplers[1].indices


def test_window_sampler_repeats_padding_when_world_exceeds_length() -> None:
    samplers = [WindowSampler(1, rank=rank, world_size=4, shuffle=False) for rank in range(4)]
    assert [len(sampler) for sampler in samplers] == [1, 1, 1, 1]
    assert [sampler.indices for sampler in samplers] == [(0,), (0,), (0,), (0,)]


def test_window_sampler_allows_empty_data_on_every_rank() -> None:
    samplers = [WindowSampler(0, rank=rank, world_size=4) for rank in range(4)]
    assert [len(sampler) for sampler in samplers] == [0, 0, 0, 0]
    assert all(tuple(sampler) == () for sampler in samplers)


def test_standard_store_checks_time_and_metadata() -> None:
    manifest = ChannelManifest(tuple(f"atmosphere_{index:02d}" for index in range(70)))
    atmosphere = torch.zeros(4, 70, 2, 3)
    local = torch.zeros(4, 8, 2, 3)
    static = torch.zeros(2, 2, 3)
    start = datetime(2024, 1, 1, tzinfo=timezone.utc)
    times = [start + timedelta(hours=index) for index in range(4)]
    metadata = {
        "source": "synthetic",
        "units": {},
        "interpolation_method": "none",
        "time_range": "2024",
        "spatial_range": "test",
        "conversion_version": "1",
    }
    assert validate_standard_store(
        atmosphere,
        local,
        static,
        times,
        [f"atmosphere_{index:02d}" for index in range(70)],
        lat=(1.0, 2.0),
        lon=(3.0, 4.0, 5.0),
        metadata=metadata,
        manifest=manifest,
    ) == tuple(times)
    with pytest.raises(ValueError, match="hourly"):
        validate_standard_store(
            atmosphere,
            local,
            static,
            [start, start + timedelta(hours=2), *times[2:]],
            [f"atmosphere_{index:02d}" for index in range(70)],
            lat=(1.0, 2.0),
            lon=(3.0, 4.0, 5.0),
            metadata=metadata,
            manifest=manifest,
        )


def test_configured_grid_coordinates_reject_wrong_range() -> None:
    from fjnowcast.train import _configured_grid_coordinates

    grid = {
        "height": 3,
        "width": 3,
        "resolution_degree": 0.01,
        "lat_min": 29.01,
        "lat_max": 29.03,
        "lat_order": "descending",
        "lon_min": 114.67,
        "lon_max": 114.69,
        "lon_order": "ascending",
    }
    assert _configured_grid_coordinates(grid, "lat", 3) == pytest.approx((29.03, 29.02, 29.01))
    assert _configured_grid_coordinates(grid, "lon", 3) == pytest.approx((114.67, 114.68, 114.69))
    with pytest.raises(ValueError, match="implies"):
        _configured_grid_coordinates({**grid, "lat_max": 29.04}, "lat", 3)
    wrong_expected = _configured_grid_coordinates({**grid, "lat_order": "ascending"}, "lat", 3)
    with pytest.raises(ValueError, match="does not match"):
        _validate_coordinates((29.03, 29.02, 29.01), "lat", 3, wrong_expected)


def test_sample_source_fingerprint_changes_with_time_and_provenance() -> None:
    from types import SimpleNamespace

    from fjnowcast.train import _sample_source_fingerprint

    base = SimpleNamespace(
        time=(datetime(2024, 1, 1, tzinfo=timezone.utc), datetime(2024, 1, 1, 1, tzinfo=timezone.utc)),
        time_length=2,
        spatial_shape=(2, 2),
        metadata={"source": "a", "conversion_version": "1", "interpolation_method": "none", "time_range": "2024", "spatial_range": "x"},
    )
    first = _sample_source_fingerprint("manifest", base, ("0",))
    changed = SimpleNamespace(**{**base.__dict__, "metadata": {**base.metadata, "source": "b"}})
    shifted = SimpleNamespace(
        **{**base.__dict__, "time": (datetime(2024, 1, 1, 2, tzinfo=timezone.utc), datetime(2024, 1, 1, 3, tzinfo=timezone.utc))}
    )
    assert first != _sample_source_fingerprint("manifest", changed, ("0",))
    assert first != _sample_source_fingerprint("manifest", shifted, ("0",))
    first_index = build_sample_index(["0"], mode="none", input_manifest=first)
    changed_index = build_sample_index(
        ["0"], mode="none", input_manifest=_sample_source_fingerprint("manifest", changed, ("0",))
    )
    assert first_index.input_manifest_hash != changed_index.input_manifest_hash
