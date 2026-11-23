from datetime import datetime, timedelta, timezone

import pytest
import torch

from fjnowcast.data.manifest import LOCAL_CHANNELS, ChannelManifest, inspect_sample_channels
from fjnowcast.data.normalization import AtmosphereNormalizer, LocalNormalizer
from fjnowcast.data.sampling import build_sample_index
from fjnowcast.data.schema import NowcastBatch
from fjnowcast.data.store import validate_standard_store
from fjnowcast.data.synthetic import make_synthetic_store, sample_synthetic_batch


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
