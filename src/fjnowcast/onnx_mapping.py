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

import numpy as np
import torch

from fjnowcast.onnx_stream import extract_named_initializers, inspect_onnx, iter_named_initializers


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
    transforms: Mapping[str, str] = field(default_factory=dict)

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
            {str(key): str(value) for key, value in data.get("transforms", {}).items()},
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
    auxiliary_initializers: list[str] = field(default_factory=list)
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
            "auxiliary_initializers": self.auxiliary_initializers,
            "buffer_classification": self.buffer_classification,
            "complete": self.complete,
            "limitation": self.limitation,
        }


class WeightMappingError(ValueError):
    """Raised when strict explicit weight mapping is incomplete or incompatible."""

    def __init__(self, report: WeightImportReport) -> None:
        self.report = report
        super().__init__(json.dumps(report.as_dict(), sort_keys=True))


def extract_preprocessing_initializers(
    onnx_path: str | Path,
    *,
    input_mean_name: str = "v96583",
    input_std_name: str = "v96585",
    output_mean_name: str = "v00001",
    output_std_name: str = "v00002",
    const_name: str = "v00000",
) -> dict[str, Any]:
    """Extract named v2 normalization and static tensors without loading weights.

    The five names are graph initializer identities from the released v2 graph.
    Keeping them explicit avoids interpreting other same-shaped constants as
    preprocessing data.
    """

    names = (
        input_mean_name,
        input_std_name,
        output_mean_name,
        output_std_name,
        const_name,
    )
    arrays = extract_named_initializers(onnx_path, names)
    inspection = inspect_onnx(onnx_path)
    dtypes = {item.name: item.dtype for item in inspection.initializers}
    for name in names:
        if dtypes.get(name) != "float":
            raise ValueError(
                f"preprocessing initializer {name!r} must be float32, found {dtypes.get(name)}"
            )
        if str(arrays[name].dtype) != "float32":
            raise ValueError(f"preprocessing initializer {name!r} decoded as {arrays[name].dtype}, not float32")
    for mean_name, std_name in (
        (input_mean_name, input_std_name),
        (output_mean_name, output_std_name),
    ):
        if arrays[mean_name].shape != arrays[std_name].shape:
            raise ValueError(f"normalization initializers {mean_name!r} and {std_name!r} differ in shape")
        if not np.isfinite(arrays[mean_name]).all():
            raise ValueError(f"normalization initializer {mean_name!r} contains non-finite values")
        scale = arrays[std_name]
        if not np.isfinite(scale).all() or np.any(scale <= 0):
            raise ValueError(f"normalization initializer {std_name!r} has invalid scale values")
    if tuple(arrays[input_mean_name].shape) != (1, 1, 78, 1, 1):
        raise ValueError(
            "input normalization must have shape [1,1,78,1,1], "
            f"got {arrays[input_mean_name].shape}"
        )
    if tuple(arrays[output_mean_name].shape) != (8, 1, 1):
        raise ValueError(
            "output normalization must have shape [8,1,1], "
            f"got {arrays[output_mean_name].shape}"
        )
    if arrays[const_name].ndim != 4 or tuple(arrays[const_name].shape[:2]) != (1, 2):
        raise ValueError(f"static const must have shape [1,2,H,W], got {arrays[const_name].shape}")
    if not np.isfinite(arrays[const_name]).all():
        raise ValueError(f"static initializer {const_name!r} contains non-finite values")
    return {
        "input_mean": arrays[input_mean_name],
        "input_std": arrays[input_std_name],
        "mean": arrays[output_mean_name],
        "std": arrays[output_std_name],
        "const": arrays[const_name],
    }


def _is_auxiliary_parameter(name: str) -> bool:
    return name.startswith("tp_head.") or name.startswith("tp_classifier.")


def generate_initializer_mapping(
    model: torch.nn.Module,
    onnx_path: str | Path,
    *,
    include_auxiliary: bool = False,
) -> MappingSpec:
    """Generate a graph-validated mapping for the supported release graphs.

    The v2 graph uses anonymous initializer names, so its mapping is derived
    from audited node names and input slots after checking a fixed graph
    fingerprint. Other graphs use exact initializer/state-dict names only.
    Tensor shape and dtype checks are performed by :func:`import_onnx_weights`;
    auxiliary TP parameters are classified separately.
    """

    inspection = inspect_onnx(onnx_path)
    # The v2 release strips learned tensor names. Recover them only from
    # validated, named ONNX nodes and exact initializer input slots.
    try:
        import onnx
    except ImportError:
        onnx = None
    if onnx is not None:
        graph_model = onnx.load(str(onnx_path), load_external_data=False)
        graph = graph_model.graph
        nodes = {node.name: node for node in graph.node}
        initializers = {item.name for item in graph.initializer}
        if "n00197" in nodes and "n06028" in nodes:
            from fjnowcast.onnx_v2_mapping import generate_v2_mapping

            return generate_v2_mapping(model, graph, nodes, initializers)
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
        transforms = dict(mapping_spec.transforms)
    elif isinstance(mapping, MappingSpec):
        limitation = mapping.limitation
        categories = dict(mapping.categories)
        transforms = dict(mapping.transforms)
        mapping = mapping.initializer_to_parameter
    else:
        limitation = "Explicit mapping only; no full alignment is claimed."
        categories = {}
        transforms = {}
    inspection = inspect_onnx(onnx_path)
    initializer_names = {item.name for item in inspection.initializers}
    report = WeightImportReport(limitation=limitation, buffer_classification=categories)
    report.auxiliary_initializers = sorted(
        name for name in initializer_names - set(mapping)
        if categories.get(name) in {"input_preprocessing_stat", "graph_constant"}
    )
    report.unmapped_initializers = sorted(
        initializer_names - set(mapping) - set(report.auxiliary_initializers)
    )
    report.invalid_mapping_keys = sorted(set(mapping) - initializer_names)
    state = model.state_dict()
    initializer_info = {item.name: item for item in inspection.initializers}
    valid_mapping: dict[str, str] = {}
    torch_dtypes = {
        "float": torch.float32,
        "float16": torch.float16,
        "double": torch.float64,
        "int8": torch.int8,
        "uint8": torch.uint8,
        "int16": torch.int16,
        "uint16": torch.uint16,
        "int32": torch.int32,
        "uint32": torch.uint32,
        "int64": torch.int64,
        "uint64": torch.uint64,
        "bool": torch.bool,
    }
    for initializer_name, parameter_name in mapping.items():
        if initializer_name not in initializer_names:
            continue
        if parameter_name not in state:
            report.missing_parameters.append(parameter_name)
            continue
        info = initializer_info[initializer_name]
        shape = tuple(info.shape)
        if transforms.get(initializer_name) == "transpose":
            if len(shape) != 2:
                report.shape_errors[initializer_name] = "transpose transform requires a rank-2 initializer"
                continue
            shape = (shape[1], shape[0])
        elif initializer_name in transforms:
            report.shape_errors[initializer_name] = f"unsupported transform {transforms[initializer_name]!r}"
            continue
        expected = state[parameter_name]
        if shape != tuple(expected.shape):
            report.shape_errors[initializer_name] = (
                f"ONNX {shape} != PyTorch {tuple(expected.shape)}"
            )
            continue
        source_dtype = torch_dtypes.get(info.dtype)
        if source_dtype != expected.dtype:
            report.dtype_errors[initializer_name] = f"ONNX {info.dtype} != PyTorch {expected.dtype}"
            continue
        valid_mapping[initializer_name] = parameter_name
    mapped_parameters = set(valid_mapping.values())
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
    with torch.no_grad():
        for initializer_name, array in iter_named_initializers(onnx_path, list(valid_mapping)):
            if transforms.get(initializer_name) == "transpose":
                array = array.T.copy()
            value = torch.as_tensor(array.copy())
            parameter_name = valid_mapping[initializer_name]
            state[parameter_name].copy_(value.to(device=state[parameter_name].device))
            report.mapped[initializer_name] = parameter_name
    return report


__all__ = [
    "MappingSpec",
    "WeightImportReport",
    "WeightMappingError",
    "extract_preprocessing_initializers",
    "generate_initializer_mapping",
    "build_onnx_mapping",
    "generate_mapping_spec",
    "import_onnx_weights",
]
