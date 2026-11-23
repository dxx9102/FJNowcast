"""Explicit ONNX-to-PyTorch weight mapping and import validation.

Mappings are name based and auditable.  This module deliberately does not
infer relationships from initializer order or fuzzy name matching; the
streaming inspection and array extraction helpers live in :mod:`onnx_stream`.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

from fjnowcast.onnx_stream import extract_named_initializers, inspect_onnx


@dataclass(frozen=True)
class MappingSpec:
    """ONNX initializer to PyTorch state-dict mapping.

    The mapping is always explicit.  ``categories`` records why an initializer
    is mapped (network parameter, reproducibility buffer, or tied value) so a
    report remains auditable without a separate user-provided JSON file.
    """

    initializer_to_parameter: Mapping[str, str]
    limitation: str = "Mapping is explicit and is not inferred from initializer order."
    categories: Mapping[str, str] = field(default_factory=dict)

    @classmethod
    def load(cls, path: str | Path) -> MappingSpec:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        mapping = data.get("initializer_to_parameter", data.get("mapping"))
        if not isinstance(mapping, dict):
            raise ValueError("mapping spec must contain an initializer_to_parameter mapping")
        categories = data.get("categories", {})
        if not isinstance(categories, dict):
            raise ValueError("mapping spec categories must be a mapping")
        return cls(
            {str(key): str(value) for key, value in mapping.items()},
            str(data.get("limitation", cls.limitation)),
            {str(key): str(value) for key, value in categories.items()},
        )


@dataclass
class WeightImportReport:
    mapped: dict[str, str] = field(default_factory=dict)
    unmapped_initializers: list[str] = field(default_factory=list)
    missing_parameters: list[str] = field(default_factory=list)
    shape_errors: dict[str, str] = field(default_factory=dict)
    dtype_errors: dict[str, str] = field(default_factory=dict)
    invalid_mapping_keys: list[str] = field(default_factory=list)
    auxiliary_parameters: list[str] = field(default_factory=list)
    buffer_classification: dict[str, str] = field(default_factory=dict)
    limitation: str = "Explicit mapping only; no full alignment is claimed."

    @property
    def complete(self) -> bool:
        return not (
            self.unmapped_initializers
            or self.invalid_mapping_keys
            or self.missing_parameters
            or self.shape_errors
            or self.dtype_errors
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "mapped": self.mapped,
            "unmapped_initializers": self.unmapped_initializers,
            "missing_parameters": self.missing_parameters,
            "shape_errors": self.shape_errors,
            "dtype_errors": self.dtype_errors,
            "invalid_mapping_keys": self.invalid_mapping_keys,
            "auxiliary_parameters": self.auxiliary_parameters,
            "buffer_classification": self.buffer_classification,
            "complete": self.complete,
            "limitation": self.limitation,
        }


class WeightMappingError(ValueError):
    """Raised when strict explicit weight mapping is incomplete or incompatible."""

    def __init__(self, report: WeightImportReport) -> None:
        self.report = report
        super().__init__(json.dumps(report.as_dict(), sort_keys=True))


def _is_auxiliary_parameter(name: str) -> bool:
    return name.startswith("tp_head.") or name.startswith("tp_classifier.")


def generate_initializer_mapping(
    model: torch.nn.Module,
    onnx_path: str | Path,
    *,
    include_auxiliary: bool = False,
) -> MappingSpec:
    """Generate a name-and-shape-auditable ONNX mapping from a model state dict.

    The released graph uses the same names as the reconstructed model for all
    published parameters and the ``mean/std/const`` buffers.  The function maps
    only exact names; shape and dtype validation remains the responsibility of
    :func:`import_onnx_weights`.  TP auxiliary heads are classified separately
    because their weights do not occur in the published graph.
    """

    inspection = inspect_onnx(onnx_path)
    state = model.state_dict()
    mapping: dict[str, str] = {}
    categories: dict[str, str] = {}
    for initializer in inspection.initializers:
        name = initializer.name
        if name in state:
            mapping[name] = name
            categories[name] = "buffer" if name in {"mean", "std", "const"} else "network_parameter"
        elif name.startswith("decoder."):
            categories[name] = "unmapped_network_initializer"
        else:
            categories[name] = "unmapped_graph_initializer"
    limitation = (
        "Identity mapping generated from exact initializer/state-dict names; "
        "hour_embed/doy_embed final biases are ONNX Identity-tied to step bias, "
        "and TP auxiliary parameters are intentionally excluded."
    )
    if include_auxiliary:
        limitation += " Auxiliary parameters were requested but cannot be recovered from this graph."
    return MappingSpec(mapping, limitation, categories)


# Descriptive aliases make the mapping rule discoverable without requiring a
# particular name in downstream audit scripts.
build_onnx_mapping = generate_initializer_mapping
generate_mapping_spec = generate_initializer_mapping


def import_onnx_weights(
    model: torch.nn.Module,
    onnx_path: str | Path,
    mapping: Mapping[str, str] | MappingSpec | None = None,
    *,
    strict: bool = True,
) -> WeightImportReport:
    """Validate and optionally load an explicit ONNX-to-state-dict mapping.

    If ``mapping`` is omitted, exact-name mapping is generated from the current
    model.  No initializer-order or fuzzy name conversion is attempted.
    """

    if mapping is None:
        mapping_spec = generate_initializer_mapping(model, onnx_path)
        mapping = mapping_spec.initializer_to_parameter
        limitation = mapping_spec.limitation
        categories = dict(mapping_spec.categories)
    elif isinstance(mapping, MappingSpec):
        limitation = mapping.limitation
        categories = dict(mapping.categories)
        mapping = mapping.initializer_to_parameter
    else:
        limitation = "Explicit mapping only; no full alignment is claimed."
        categories = {}
    inspection = inspect_onnx(onnx_path)
    initializer_names = {item.name for item in inspection.initializers}
    report = WeightImportReport(limitation=limitation, buffer_classification=categories)
    report.unmapped_initializers = sorted(initializer_names - set(mapping))
    report.invalid_mapping_keys = sorted(set(mapping) - initializer_names)
    state = model.state_dict()
    requested = [name for name in mapping if name in initializer_names]
    arrays = extract_named_initializers(onnx_path, requested) if requested else {}
    converted: dict[str, torch.Tensor] = {}
    for initializer_name, parameter_name in mapping.items():
        if initializer_name not in initializer_names:
            continue
        if parameter_name not in state:
            report.missing_parameters.append(parameter_name)
            continue
        value = torch.as_tensor(arrays[initializer_name])
        expected = state[parameter_name]
        if tuple(value.shape) != tuple(expected.shape):
            report.shape_errors[initializer_name] = (
                f"ONNX {tuple(value.shape)} != PyTorch {tuple(expected.shape)}"
            )
            continue
        if value.dtype != expected.dtype:
            report.dtype_errors[initializer_name] = f"ONNX {value.dtype} != PyTorch {expected.dtype}"
            continue
        converted[parameter_name] = value
        report.mapped[initializer_name] = parameter_name
    mapped_parameters = set(report.mapped.values())
    for parameter_name in state:
        if parameter_name in mapped_parameters:
            continue
        if _is_auxiliary_parameter(parameter_name):
            report.auxiliary_parameters.append(parameter_name)
        elif parameter_name not in report.missing_parameters:
            report.missing_parameters.append(parameter_name)
    report.missing_parameters.sort()
    report.auxiliary_parameters.sort()
    if strict and not report.complete:
        raise WeightMappingError(report)
    if converted:
        state.update(converted)
        model.load_state_dict(state, strict=False)
    return report


__all__ = [
    "MappingSpec",
    "WeightImportReport",
    "WeightMappingError",
    "generate_initializer_mapping",
    "build_onnx_mapping",
    "generate_mapping_spec",
    "import_onnx_weights",
]
