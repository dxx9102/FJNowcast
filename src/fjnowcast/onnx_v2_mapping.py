"""Graph-edge mapping for the audited FuXi-Nowcast v2 release graph."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch


def generate_v2_mapping(
    model: torch.nn.Module,
    graph: Any,
    nodes: Mapping[str, Any],
    initializers: set[str],
) -> Any:
    """Map v2 parameters by checked operator edges, never initializer order."""

    import hashlib

    from fjnowcast.onnx_mapping import MappingSpec

    # This fingerprint covers graph structure and external-data references,
    # not bytes in model.data. The extractor checks sidecar range bounds;
    # deployments needing content integrity should pin its SHA256 as well.
    graph_fingerprint = hashlib.sha256(graph.SerializeToString(deterministic=True)).hexdigest()
    expected_fingerprint = "d0d61b1aa07ce6ed29a4a87c9affbbde58801d2aab3ef3b2fd1c54baa6f8ab9e"
    if graph_fingerprint != expected_fingerprint:
        raise ValueError(
            "v2 graph fingerprint mismatch: expected the audited FuXi_Nowcast_v2 graph, "
            f"found {graph_fingerprint}"
        )

    mapping: dict[str, str] = {}
    transforms: dict[str, str] = {}
    categories: dict[str, str] = {}
    graph_values = initializers | {value.name for value in graph.input}
    graph_values.update(output for item in graph.node for output in item.output)

    def bind(node_name: str, op_type: str, parameter_inputs: Mapping[int, str]) -> None:
        node = nodes.get(node_name)
        if node is None or node.op_type != op_type:
            raise ValueError(f"v2 graph template mismatch at {node_name}: expected {op_type}")
        if not node.input or node.input[0] not in graph_values:
            raise ValueError(
                f"v2 graph template mismatch at {node_name}: data input is not connected to graph"
            )
        for input_index, target in parameter_inputs.items():
            if input_index >= len(node.input) or node.input[input_index] not in initializers:
                raise ValueError(
                    f"v2 graph template mismatch at {node_name} input {input_index}: expected initializer edge"
                )
            name = node.input[input_index]
            if name in mapping:
                raise ValueError(f"v2 initializer {name!r} is assigned more than once")
            mapping[name] = target
            categories[name] = "network_parameter"
            if op_type == "MatMul":
                transforms[name] = "transpose"

    def dense(node_name: str, target: str, *, shared_bias: bool = False) -> None:
        parameters = {1: f"{target}.weight"}
        if not shared_bias:
            parameters[2] = f"{target}.bias"
        bind(node_name, "Gemm", parameters)

    for name, target in (("v00000", "const"), ("v00001", "mean"), ("v00002", "std")):
        if name not in initializers:
            raise ValueError(f"v2 graph is missing required initializer {name!r}")
        mapping[name] = target
        categories[name] = "buffer"
    bind(
        "n00094",
        "Conv",
        {1: "decoder.patch_embed.input_proj.weight", 2: "decoder.patch_embed.input_proj.bias"},
    )
    bind("n00119", "Mul", {1: "decoder.patch_embed.norm.weight"})
    bind(
        "n00120",
        "Conv",
        {1: "decoder.const_embed.proj.weight", 2: "decoder.const_embed.proj.bias"},
    )
    bind("n00145", "Mul", {1: "decoder.const_embed.norm.weight"})
    time_layers = (
        ("n00160", "step_embed.mlp.0"),
        ("n00163", "step_embed.mlp.2"),
        ("n00176", "hour_embed.mlp.0"),
        ("n00179", "hour_embed.mlp.2"),
        ("n00190", "doy_embed.mlp.0"),
        ("n00193", "doy_embed.mlp.2"),
    )
    for node, target in time_layers:
        dense(node, f"decoder.{target}", shared_bias=node in {"n00179", "n00193"})

    block_template = (
        (0, "Gemm", ("adaln.1.weight", "adaln.1.bias")),
        (33, "Mul", ("norm1.weight",)),
        (43, "MatMul", ("attn.wq.weight",)),
        (44, "MatMul", ("attn.wk.weight",)),
        (45, "MatMul", ("attn.wv.weight",)),
        (197, "MatMul", ("attn.wo.weight",)),
        (210, "Mul", ("norm2.weight",)),
        (214, "MatMul", ("mlp.fc1.weight",)),
        (238, "MatMul", ("mlp.fc2.weight",)),
    )
    for index in range(24):
        prefix = f"decoder.layers.{index // 6}.blocks.{index % 6}"
        base = 197 + 243 * index
        for delta, op, suffixes in block_template:
            node_name = f"n{base + delta:05d}"
            if op == "Gemm":
                bind(node_name, op, {1: f"{prefix}.{suffixes[0]}", 2: f"{prefix}.{suffixes[1]}"})
            else:
                bind(node_name, op, {1: f"{prefix}.{suffixes[0]}"})

    branches = (
        ("upper_head", "n06028", "n06029", "n06032", "n06091"),
        ("lower_head", "n06102", "n06103", "n06106", "n06165"),
    )
    for branch, matmul, add, dense_node, deconv in branches:
        base = f"decoder.pred_layer.0.{branch}"
        bind(matmul, "MatMul", {1: f"{base}.linear.weight"})
        bind(add, "Add", {0: f"{base}.linear.bias"})
        dense(dense_node, f"{base}.adaln.scale_shift.1")
        bind(
            deconv,
            "ConvTranspose",
            {1: f"{base}.deconv.deconv.weight", 2: f"{base}.deconv.deconv.bias"},
        )
    bind("n06177", "Sigmoid", {0: "decoder.alpha_layer.0"})

    state = model.state_dict()
    missing_targets = sorted(set(mapping.values()) - set(state))
    if missing_targets:
        raise ValueError(f"v2 mapping targets absent from model state_dict: {missing_targets}")
    for index in range(24):
        base = 197 + 243 * index
        qkv_inputs = [nodes[f"n{base + offset:05d}"].input[0] for offset in (43, 44, 45)]
        if len(set(qkv_inputs)) != 1:
            raise ValueError(f"v2 Q/K/V projections do not share the block input at block {index}")

    producers = {output: node for node in graph.node for output in node.output}
    step_bias = nodes["n00163"].input[2]
    for name in ("n00179", "n00193"):
        alias = nodes[name].input[2]
        producer = producers.get(alias)
        if producer is None or producer.op_type != "Identity" or producer.input != [step_bias]:
            raise ValueError(f"v2 shared time bias edge is invalid at {name}")
    expected = set(state) - {"tp_head.weight", "tp_head.bias"}
    if set(mapping.values()) != expected:
        raise ValueError(
            "v2 mapping is not complete for the model state_dict: "
            f"missing={sorted(expected - set(mapping.values()))}, extra={sorted(set(mapping.values()) - expected)}"
        )
    for name in initializers - set(mapping):
        categories[name] = "input_preprocessing_stat" if name in {"v96583", "v96585"} else "graph_constant"
    initializer_shapes = {
        initializer.name: tuple(initializer.dims)
        for initializer in graph.initializer
    }
    initializer_dtypes = {
        initializer.name: initializer.data_type
        for initializer in graph.initializer
    }
    dtype_map = {1: torch.float32}
    for initializer_name, target_name in mapping.items():
        shape = initializer_shapes[initializer_name]
        if transforms.get(initializer_name) == "transpose":
            shape = shape[::-1]
        target = state[target_name]
        if shape != tuple(target.shape):
            raise ValueError(
                f"v2 initializer {initializer_name!r} maps to {target_name!r} with "
                f"shape {shape}, expected {tuple(target.shape)}"
            )
        actual_dtype = dtype_map.get(initializer_dtypes[initializer_name])
        if actual_dtype != target.dtype:
            raise ValueError(
                f"v2 initializer {initializer_name!r} maps to {target_name!r} with "
                f"dtype {actual_dtype}, expected {target.dtype}"
            )
    return MappingSpec(
        mapping,
        "v2 mapping follows checked ONNX node names, operation types, input slots, and shared-bias Identity edges.",
        categories,
        transforms,
    )
