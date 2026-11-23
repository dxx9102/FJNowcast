"""Data contracts and preprocessing helpers."""

from fjnowcast.data.manifest import (
    LOCAL_CHANNELS,
    ChannelManifest,
    inspect_sample_channels,
    validate_channel_manifest,
)
from fjnowcast.data.normalization import (
    AtmosphereNormalizer,
    LocalNormalizer,
    normalize_atmosphere,
    normalize_local,
)
from fjnowcast.data.sampling import TrainingWindowSampler, WindowSampler, select_training_step
from fjnowcast.data.schema import NowcastBatch
from fjnowcast.data.static import StaticFields, extract_static_fields
from fjnowcast.data.store import StandardStore, validate_standard_store
from fjnowcast.data.synthetic import SyntheticStore, make_synthetic_store, sample_synthetic_batch
from fjnowcast.data.zarr import (
    StandardZarrLoader,
    StandardZarrStore,
    WindowedZarrDataset,
    ZarrDataset,
    ZarrNowcastDataset,
    ZarrStore,
    ZarrWindowDataset,
    collate_nowcast_batches,
    load_standard_zarr,
    load_zarr,
    open_standard_zarr,
)

__all__ = [
    "LOCAL_CHANNELS",
    "AtmosphereNormalizer",
    "ChannelManifest",
    "LocalNormalizer",
    "NowcastBatch",
    "StandardZarrStore",
    "StandardZarrLoader",
    "StaticFields",
    "StandardStore",
    "SyntheticStore",
    "TrainingWindowSampler",
    "WindowSampler",
    "WindowedZarrDataset",
    "ZarrDataset",
    "ZarrNowcastDataset",
    "ZarrStore",
    "ZarrWindowDataset",
    "collate_nowcast_batches",
    "load_standard_zarr",
    "load_zarr",
    "extract_static_fields",
    "inspect_sample_channels",
    "normalize_atmosphere",
    "normalize_local",
    "validate_channel_manifest",
    "make_synthetic_store",
    "sample_synthetic_batch",
    "select_training_step",
    "open_standard_zarr",
    "validate_standard_store",
]
