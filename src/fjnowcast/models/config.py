"""Typed model configurations matching the documented full and tiny variants."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ModelConfig:
    name: str
    input_size: int
    history_frames: int
    input_channels: int
    output_channels: int
    patch_size: int
    embed_dim: int
    stages: int
    blocks_per_stage: int
    attention_heads: int
    head_dim: int
    swiglu_hidden_dim: int
    tsp_kernel: int = 15
    tp_classes: int = 11

    def __post_init__(self) -> None:
        if self.history_frames != 3 or self.input_channels != 78 or self.output_channels != 8:
            raise ValueError("the public nowcast contract requires 3, 78, and 8 channels")
        if self.input_size % self.patch_size:
            raise ValueError("input_size must be divisible by patch_size")
        if self.stages != 4 or self.blocks_per_stage != 6 or self.tsp_kernel != 15 or self.tp_classes != 11:
            raise ValueError("the documented architecture requires 24 blocks, TSP 15, and 11 TP classes")
        if self.embed_dim <= 0 or self.blocks_per_stage <= 0 or self.attention_heads <= 0:
            raise ValueError("model dimensions must be positive")
        if self.head_dim <= 0 or self.swiglu_hidden_dim <= 0:
            raise ValueError("attention and MLP dimensions must be positive")

    @property
    def token_size(self) -> int:
        return self.input_size // self.patch_size

    @property
    def attention_dim(self) -> int:
        return self.attention_heads * self.head_dim

    @property
    def is_full(self) -> bool:
        return self.name == "full"

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any]) -> ModelConfig:
        fields = {field for field in cls.__dataclass_fields__}
        values = {key: mapping[key] for key in fields if key in mapping}
        return cls(**values)


def tiny_config() -> ModelConfig:
    return ModelConfig("tiny", 64, 3, 78, 8, 8, 128, 4, 6, 4, 32, 256)


def full_config() -> ModelConfig:
    return ModelConfig("full", 768, 3, 78, 8, 8, 1024, 4, 6, 24, 42, 2752)


def load_model_config(path_or_name: str | Path) -> ModelConfig:
    """Load one YAML config or use the built-in full/tiny values."""

    value = str(path_or_name)
    if value in {"tiny", "full"}:
        return tiny_config() if value == "tiny" else full_config()
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError("loading YAML model configs requires PyYAML") from exc
    path = Path(path_or_name)
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return ModelConfig.from_mapping(data)
