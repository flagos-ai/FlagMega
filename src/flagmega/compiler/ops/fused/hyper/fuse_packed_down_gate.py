# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Fuse IQ4_XS projection, low-rank SiLU, and scalar stream injection."""

from collections import Counter
from dataclasses import replace

from flagmega.compiler.core.rewrite.engine.fusion_registry import register_fusion_matcher
from flagmega.compiler.ops.fused.fuse_hc_regions import _find_sibling_injection, _unpack_head_silu_scale_slice
from flagmega.compiler.ops.fused.fuse_structured_regions import _build_region_node, _is_single_owner_float
from flagmega.ir import DType, Node, QuantizedTensorType, TensorLayout, logical_type
from flagmega.ir.fusion.op_fusion import has_ops
from flagmega.ir.schemas.execution_mesh import ExecutionMesh, with_execution_mesh


def _packed_down_parts(head, nodes, uses, protected):
    if head.op not in {"math.silu", "math.scale"} or not _is_single_owner_float(head.type):
        return None
    head_type = logical_type(head.type)
    if head_type.dtype != DType.FLOAT32 or head_type.rank != 2 or not head_type.shape[1].is_fixed:
        return None
    rank = head_type.shape[1].fixed_value
    projection, head_scale, silu, head_body, head_dead = _unpack_head_silu_scale_slice(
        head, rank, nodes, uses, protected,
    )
    if (
        not silu or projection.op != "math.matmul" or projection.id in protected
        or uses[projection.id] != 2 or has_ops(projection.attrs)
        or projection.attrs.get("activation_quantization") != "ggml_q8_1_fp32"
        or projection.attrs.get("transpose_a") or not projection.attrs.get("transpose_b")
    ):
        return None
    source, weights = (nodes[value] for value in projection.inputs)
    source_type = logical_type(source.type)
    weight_type = logical_type(weights.type)
    result_type = logical_type(projection.type)
    if (
        not isinstance(weight_type, QuantizedTensorType) or weight_type.encoding.name != "iq4_xs"
        or weights.op != "tensors.quantize" or len(weights.inputs) != 1 or source.id == weights.id
        or source_type.dtype != DType.FLOAT32 or source_type.rank != 2 or source_type.layout != TensorLayout()
        or not source_type.shape[1].is_fixed or not 0 < source_type.shape[1].fixed_value <= 8192
        or source_type.shape[1].fixed_value % 2048
        or result_type.dtype != DType.FLOAT32 or result_type.rank != 2
        or result_type.shape[0] != head_type.shape[0] or result_type.shape[1].fixed_value != rank + 4
    ):
        return None
    injection = _find_sibling_injection(projection, rank, nodes, uses, protected)
    if injection is None:
        return None
    return source, weights, projection, rank, head_scale, head_body, head_dead, injection


def preserve_packed_down_gate(module):
    """Keep scalar expression boundaries before distribution and layout planning."""
    uses = Counter(value for node in module.nodes for value in node.inputs)
    protected = {value for fn in module.functions for value in (*fn.parameters, *fn.outputs)}
    candidates = set()
    for node in module.nodes:
        match = _packed_down_parts(node, module.node_map, uses, protected)
        if match is not None:
            _, _, projection, _, _, _, head_dead, injection = match
            candidates.update((projection.id, *head_dead, *injection[-1]))
    if not candidates:
        return module
    return replace(module, nodes=tuple(
        with_execution_mesh(
            replace(node, metadata={**node.metadata, "packed_down_gate_candidate": True,
                                    "kernel_program_kind": "ordinary"}),
            ExecutionMesh.dynamic(),
        ) if node.id in candidates else node
        for node in module.nodes
    ))


@register_fusion_matcher(
    name="FusePackedHcDownGate", pattern="residual_stream_mix", egraph=False, multi_output=True, order=8,
)
def _match_packed_down_gate(head, nodes, uses, protected):
    match = _packed_down_parts(head, nodes, uses, protected)
    if match is None:
        return None
    source, weights, projection, rank, head_scale, head_body, head_dead, injection = match
    gate, gate_in_scale, gate_out_scale, gate_body, gate_dead = injection
    fused_id = f"{head.id}_packed_down"
    while fused_id in nodes:
        fused_id += "_"
    region = _build_region_node(
        fused_id, (source, weights), (replace(projection, metadata={}), *head_body, *gate_body),
        (head.id, gate.id), pattern="residual_stream_mix",
        schedule_hint={
            "fusion_kind": "packed_hc_down_gate", "rank": rank,
            "head_scale": head_scale, "gate_in_scale": gate_in_scale, "gate_out_scale": gate_out_scale,
        },
        metadata={**head.metadata, "kernel_program_kind": "ordinary"},
    )
    region = with_execution_mesh(region, ExecutionMesh.dynamic())
    down = Node(head.id, "builtin.get_item", (region.id,), head.type, attrs={"index": 0}, metadata=head.metadata)
    injected = Node(gate.id, "builtin.get_item", (region.id,), gate.type, attrs={"index": 1}, metadata=gate.metadata)
    retired = tuple(dict.fromkeys((projection.id, *head_dead, *gate_dead)))
    chain = tuple(nodes[nid] for nid in retired)
    return (region, down, injected), retired, chain, "residual_stream_mix", "packed_hc_down_gate"
