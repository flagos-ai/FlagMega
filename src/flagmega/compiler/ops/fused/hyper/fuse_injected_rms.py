# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Fuse a gated residual injection with the RMSNorm of each updated stream."""

from collections import Counter
from dataclasses import replace

from flagmega.compiler.core.rewrite.engine.fusion_registry import register_fusion_matcher
from flagmega.compiler.ops.fused.fuse_gated_blocks import _match_outer_gated_add_parts
from flagmega.compiler.ops.fused.fuse_structured_regions import _build_region_node, _is_single_owner_float
from flagmega.ir import DType, Node, TensorLayout, logical_type
from flagmega.ir.fusion.op_fusion import has_ops
from flagmega.ir.schemas.execution_mesh import ExecutionMesh, with_execution_mesh


def _injection_parts(norm, nodes, uses, protected):
    if (
        norm.op != "nn.rms_norm" or has_ops(norm.attrs) or not _is_single_owner_float(norm.type)
        or norm.attrs.get("compute_profile", "default") != "default"
    ):
        return None
    grouped, weight = (nodes[value] for value in norm.inputs)
    if grouped.op != "tensors.reshape" or has_ops(grouped.attrs) or uses[grouped.id] != 1 or grouped.id in protected:
        return None
    added = nodes[grouped.inputs[0]]
    if added.metadata.get("round_residual_product"):
        return None
    outer = _match_outer_gated_add_parts(added, nodes, uses, protected, peel_gate=False)
    if outer is None:
        return None
    residual, branch, gate, streams, width, body, dead, chain, gate_hint = outer
    captures = (residual, branch, gate, weight)
    if len({value.id for value in captures}) != len(captures):
        return None
    output_type, weight_type = map(logical_type, (norm.type, weight.type))
    if (
        output_type.rank != 3 or output_type.dtype != DType.FLOAT32
        or tuple(dim.fixed_value for dim in output_type.shape[1:]) != (streams, width)
        or not 1 < streams <= 8 or not 1 <= width <= 4096
        or weight_type.dtype != DType.FLOAT32 or weight_type.shape != output_type.shape[1:]
        or any(logical_type(value.type).layout != TensorLayout() for value in (*captures, norm))
    ):
        return None
    return grouped, added, captures, body, dead, chain, gate_hint


def preserve_injected_rms(module):
    """Keep candidate nodes scalar and assign their task domain before distribution."""
    uses = Counter(value for node in module.nodes for value in node.inputs)
    protected = {value for fn in module.functions for value in (*fn.parameters, *fn.outputs)}
    members = set()
    for node in module.nodes:
        parts = _injection_parts(node, module.node_map, uses, protected)
        if parts is not None:
            grouped, added, _, _, dead, _, _ = parts
            members.update((node.id, grouped.id, added.id, *dead))
    if not members:
        return module
    return replace(module, nodes=tuple(
        with_execution_mesh(
            replace(node, metadata={**node.metadata, "gated_rms_candidate": True, "kernel_program_kind": "ordinary"}),
            ExecutionMesh.dynamic(),
        ) if node.id in members else node
        for node in module.nodes
    ))


@register_fusion_matcher(
    name="FuseInjectedStreamRms", pattern="residual_stream_mix", root_op="nn.rms_norm",
    egraph=False, multi_output=True, order=9,
)
def _match_injected_stream_rms(norm, nodes, uses, protected):
    parts = _injection_parts(norm, nodes, uses, protected)
    if parts is None:
        return None
    grouped, added, captures, injection, dead, chain, gate_hint = parts
    body = (*injection, *(replace(node, metadata={}) for node in (added, grouped, norm)))
    fused_id = f"{norm.id}_injected"
    while fused_id in nodes:
        fused_id += "_"
    region = _build_region_node(
        fused_id, captures, body, (added.id, norm.id), pattern="residual_stream_mix",
        schedule_hint={
            "fusion_kind": "injected_stream_rms",
            "epsilon": float(norm.attrs["epsilon"]),
            "weight_bias": float(norm.attrs["weight_bias"]),
            **gate_hint,
        },
        metadata={**norm.metadata, "kernel_program_kind": "ordinary"},
    )
    region = with_execution_mesh(region, ExecutionMesh.dynamic())
    updated = Node(added.id, "builtin.get_item", (region.id,), added.type, attrs={"index": 0}, metadata=added.metadata)
    normalized = Node(norm.id, "builtin.get_item", (region.id,), norm.type, attrs={"index": 1}, metadata=norm.metadata)
    retired = (*dead, added.id, grouped.id)
    return (region, updated, normalized), retired, (*chain, norm), "residual_stream_mix", "injected_stream_rms"
