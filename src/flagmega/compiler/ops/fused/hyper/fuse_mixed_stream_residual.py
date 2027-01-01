# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Fuse scalar-gated branch combination into outer residual stream injection."""

from collections import Counter
from dataclasses import replace

from flagmega.compiler.core.rewrite.engine.fusion_registry import register_fusion_matcher
from flagmega.compiler.ops.fused.fuse_gated_blocks import _match_outer_gated_add_parts
from flagmega.compiler.ops.fused.fuse_structured_regions import _build_region_node
from flagmega.ir import DType, TensorLayout, logical_type
from flagmega.ir.fusion.op_fusion import has_ops
from flagmega.ir.schemas.execution_mesh import ExecutionMesh, with_execution_mesh


def _mixed_stream_parts(node, nodes, uses, protected):
    outer = _match_outer_gated_add_parts(node, nodes, uses, protected, peel_gate=False)
    if outer is None or node.metadata.get("round_residual_product"):
        return None
    residual, branch, injection, streams, hidden, body, dead, chain, _ = outer
    if branch.op != "math.add" or has_ops(branch.attrs) or uses[branch.id] != 1 or branch.id in protected:
        return None
    branch_type = logical_type(branch.type)
    if branch_type.dtype != DType.FLOAT32:
        return None
    for ungated_idx, gated_idx in ((0, 1), (1, 0)):
        left, scaled = (nodes[branch.inputs[i]] for i in (ungated_idx, gated_idx))
        if scaled.op != "math.mul" or has_ops(scaled.attrs) or uses[scaled.id] != 1 or scaled.id in protected:
            continue
        for right_idx, gate_idx in ((0, 1), (1, 0)):
            right, expanded = (nodes[scaled.inputs[i]] for i in (right_idx, gate_idx))
            if expanded.op != "tensors.broadcast_to" or has_ops(expanded.attrs):
                continue
            if uses[expanded.id] != 1 or expanded.id in protected:
                continue
            gate = nodes[expanded.inputs[0]]
            gate_type = logical_type(gate.type)
            if (
                logical_type(left.type) != branch_type or logical_type(right.type) != branch_type
                or gate_type.rank != 2 or gate_type.dtype != DType.FLOAT32
                or gate_type.shape[0] != branch_type.shape[0] or gate_type.shape[1].fixed_value != 1
            ):
                continue
            prefix = (expanded, scaled, branch)
            inline_sigmoid = (
                gate.op == "math.sigmoid" and not has_ops(gate.attrs)
                and gate.attrs.get("math_mode", "fast") == "fast"
                and uses[gate.id] == 1 and gate.id not in protected
            )
            if inline_sigmoid:
                prefix = (gate, *prefix)
                gate = nodes[gate.inputs[0]]
            captures = (residual, left, right, gate, injection)
            if len({value.id for value in captures}) != len(captures):
                continue
            if any(logical_type(value.type).layout != TensorLayout() for value in captures):
                continue
            body_nodes = (*tuple(replace(value, metadata={}) for value in prefix), *body)
            retired = (*tuple(value.id for value in prefix), *dead)
            return captures, body_nodes, retired, (*prefix, *chain), streams, hidden, inline_sigmoid
    return None


def preserve_mixed_stream_residual(module):
    """Select one consistent owner and scalar storage for the future mixed-stream region."""
    uses = Counter(value for node in module.nodes for value in node.inputs)
    protected = {value for fn in module.functions for value in (*fn.parameters, *fn.outputs)}
    members = set()
    for node in module.nodes:
        match = _mixed_stream_parts(node, module.node_map, uses, protected)
        if match is not None:
            members.update((node.id, *match[2]))
    if not members:
        return module
    return replace(module, nodes=tuple(
        with_execution_mesh(
            replace(node, metadata={
                **node.metadata, "mixed_stream_candidate": True, "kernel_program_kind": "ordinary",
            }),
            ExecutionMesh.dynamic(),
        ) if node.id in members else node
        for node in module.nodes
    ))


@register_fusion_matcher(
    name="FuseMixedStreamResidual", pattern="residual_stream_mix", root_op="math.add", egraph=False, order=70,
)
def _match_mixed_stream_residual(node, nodes, uses, protected):
    match = _mixed_stream_parts(node, nodes, uses, protected)
    if match is None:
        return None
    captures, body, retired, chain, streams, hidden, inline_sigmoid = match
    fused = _build_region_node(
        node.id, captures, (*body, replace(node, metadata={})), (node.id,),
        pattern="residual_stream_mix",
        schedule_hint={
            "fusion_kind": "mixed_stream_residual", "streams": streams, "hidden": hidden,
            "gate_sigmoid": inline_sigmoid,
        },
        metadata={**node.metadata, "kernel_program_kind": "ordinary"},
    )
    fused = with_execution_mesh(fused, ExecutionMesh.dynamic())
    return fused, retired, chain, "residual_stream_mix", "mixed_stream_residual"
