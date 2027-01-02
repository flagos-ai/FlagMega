# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Form singleton FP32 expert regions over directly addressable packed banks."""

from collections import Counter
from dataclasses import replace

from flagmega.compiler.core.rewrite.engine.fusion_registry import register_fusion_matcher
from flagmega.compiler.ops.fused.fuse_gated_blocks import _unpack_silu_mul
from flagmega.compiler.ops.fused.fuse_structured_regions import _build_region_node
from flagmega.ir.core.model import DType, Node, QuantizedTensorType, TensorType, logical_type
from flagmega.ir.fusion.op_fusion import has_ops
from flagmega.ir.schemas.execution_mesh import ExecutionMesh, with_execution_mesh


def _packed_projection(node, nodes, uses, protected, encodings):
    if (
        node.op != "nn.grouped_matmul" or not node.attrs["transpose_weight"] or has_ops(node.attrs)
        or uses[node.id] != 1 or node.id in protected
    ):
        return None
    value, weight, ids = (nodes[value] for value in node.inputs)
    value_type, weight_type, ids_type = (logical_type(n.type) for n in (value, weight, ids))
    result_type = logical_type(node.type)
    if (
        not isinstance(value_type, TensorType) or value_type.dtype != DType.FLOAT32
        or not isinstance(result_type, TensorType) or result_type.dtype != DType.FLOAT32
        or not isinstance(weight_type, QuantizedTensorType) or weight_type.encoding.name not in encodings
        or not isinstance(ids_type, TensorType) or ids_type.shape[0].fixed_value != 1
        or ids_type.shape[1].fixed_value != 8
        or not all(dim.is_fixed for dim in weight_type.shape)
        or weight_type.shape[2].fixed_value % 256 != 0
    ):
        return None
    # Direct projections use the interleaved scale and code bytes of the GGML
    # weight. Staged bank handles and auxiliary scale operands use other kernels.
    if weight.op != "tensors.quantize" or len(weight.inputs) != 1:
        return None
    return value, weight, ids


def _region(node, captures, body, kind, *, encoding):
    metadata = {**node.metadata, "kernel_program_kind": "ordinary"}
    fused = _build_region_node(
        node.id, captures, body, (node.id,), pattern="routed_moe_mlp",
        schedule_hint={"fusion_kind": kind, "encoding": encoding},
        metadata=metadata,
    )
    return with_execution_mesh(fused, ExecutionMesh.dynamic())


def _packed_routed_gate_up(node, nodes, uses, protected):
    if node.op != "math.mul":
        return None
    match = _unpack_silu_mul(node, nodes, uses, protected)
    if match is None:
        return None
    gate_id, up_id, silu_ids = match
    gate, up = nodes[gate_id], nodes[up_id]
    gate_match = _packed_projection(gate, nodes, uses, protected, ("iq4_xs", "q4_0"))
    up_match = _packed_projection(up, nodes, uses, protected, ("iq4_xs", "q4_0"))
    if gate_match is None or up_match is None:
        return None
    value, gate_weight, ids = gate_match
    up_value, up_weight, up_ids = up_match
    if (
        logical_type(value.type).rank != 2 or value.id != up_value.id or ids.id != up_ids.id
        or gate.type != up.type or gate_weight.type != up_weight.type
    ):
        return None
    captures = (value, gate_weight, up_weight, ids)
    if len({capture.id for capture in captures}) != len(captures):
        return None
    silu = nodes[silu_ids[0]] if silu_ids else next(iter(node.attrs["pre_ops"].values())).nodes[1]
    if silu.attrs.get("math_mode", "fast") != "fast":
        return None
    return captures, gate, up, silu_ids


def preserve_packed_routed_gate_up(module):
    """Keep singleton packed experts in scalar SSA until post-distribution fusion."""
    uses = Counter(value for node in module.nodes for value in node.inputs)
    protected = {value for fn in module.functions for value in (*fn.parameters, *fn.outputs)}
    marked = set()
    for node in module.nodes:
        match = _packed_routed_gate_up(node, module.node_map, uses, protected)
        if match is not None:
            _, _, _, silu_ids = match
            marked.update((node.id, *silu_ids))
    if not marked:
        return module
    nodes = tuple(
        with_execution_mesh(
            replace(node, metadata={**node.metadata, "packed_routed_gate_up_candidate": True,
                                    "kernel_program_kind": "ordinary"}),
            ExecutionMesh.dynamic(),
        ) if node.id in marked else node
        for node in module.nodes
    )
    return replace(module, nodes=nodes)


@register_fusion_matcher(
    name="FusePackedRoutedGateUp", pattern="routed_moe_mlp", root_op="math.mul", order=16,
    egraph=False,
)
def _match_routed_gate_up(node, nodes, uses, protected):
    match = _packed_routed_gate_up(node, nodes, uses, protected)
    if match is None:
        return None
    captures, gate, up, silu_ids = match
    silu = (
        replace(nodes[silu_ids[0]], metadata={}) if silu_ids
        else Node(f"{node.id}.gate_silu", "math.silu", (gate.id,), gate.type)
    )
    body = (
        replace(gate, metadata={}), replace(up, metadata={}), silu,
        Node(node.id, "math.mul", (silu.id, up.id), node.type),
    )
    kind = "routed_bank_gate_up"
    encoding = logical_type(captures[1].type).encoding.name
    fused = _region(node, captures, body, kind, encoding=encoding)
    dead = (gate.id, up.id, *silu_ids)
    return fused, dead, (*map(nodes.__getitem__, dead), node), "routed_moe_mlp", kind


@register_fusion_matcher(
    name="FusePackedRoutedDown", pattern="routed_moe_mlp", root_op="nn.moe_combine", order=17,
    egraph=False,
)
def _match_routed_down(node, nodes, uses, protected):
    if node.op != "nn.moe_combine" or has_ops(node.attrs):
        return None
    projection, scores = (nodes[value] for value in node.inputs)
    match = _packed_projection(projection, nodes, uses, protected, ("iq4_xs", "q5_k", "q4_0"))
    if match is None:
        return None
    value, weight, ids = match
    if logical_type(value.type).rank != 3 or logical_type(scores.type).dtype != DType.FLOAT32:
        return None
    captures = (value, weight, ids, scores)
    if len({capture.id for capture in captures}) != len(captures):
        return None
    body = (replace(projection, metadata={}), replace(node, metadata={}))
    kind = "routed_bank_down"
    fused = _region(node, captures, body, kind, encoding=logical_type(weight.type).encoding.name)
    return fused, (projection.id,), (projection, node), "routed_moe_mlp", kind
