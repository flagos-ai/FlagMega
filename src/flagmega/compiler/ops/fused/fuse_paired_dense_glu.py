# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Recognize paired scalar BF16 projections with a SiLU product epilogue."""

from collections import Counter
from collections.abc import Mapping
from dataclasses import replace

from flagmega.compiler.core.rewrite.engine.fusion_registry import register_fusion_matcher
from flagmega.compiler.ops.fused.fuse_gated_blocks import _unpack_silu_mul
from flagmega.compiler.ops.fused.fuse_structured_regions import _build_region_node, _is_single_owner_float
from flagmega.ir.core.model import DType, Node, logical_type
from flagmega.ir.fusion.op_fusion import has_ops
from flagmega.ir.schemas.execution_mesh import ExecutionMesh, node_execution_mesh, with_execution_mesh

_TASK_MESH = ExecutionMesh.dynamic()


def _paired_dense_glu(node: Node, node_map: Mapping[str, Node], uses: Counter[str], protected: set[str]):
    if not _is_single_owner_float(node.type):
        return None
    out = logical_type(node.type)
    if out.dtype != DType.BFLOAT16 or out.rank != 2 or out.shape[0].value != 1 or not out.shape[1].is_fixed:
        return None
    unpacked = _unpack_silu_mul(node, node_map, uses, protected)
    if unpacked is None:
        return None
    gate_id, up_id, extra = unpacked
    silu = node_map[extra[0]] if extra else next(iter(node.attrs["pre_ops"].values())).nodes[1]
    if silu.attrs.get("math_mode", "fast") != "fast":
        return None
    if gate_id == up_id or any(uses[value] != 1 or value in protected for value in (gate_id, up_id)):
        return None
    gate, up = node_map[gate_id], node_map[up_id]
    if any(
        projection.op != "math.matmul"
        or projection.type != node.type
        or projection.metadata.get("kernel_program_kind") != "ordinary"
        or node_execution_mesh(projection) != _TASK_MESH
        or has_ops(projection.attrs)
        or projection.attrs.get("transpose_a")
        or not projection.attrs.get("transpose_b")
        or projection.attrs.get("round_product")
        or projection.attrs.get("reduction_order", "relaxed") != "relaxed"
        or projection.attrs.get("activation_quantization")
        for projection in (gate, up)
    ) or gate.inputs[0] != up.inputs[0]:
        return None
    x, wg, wu = (node_map[value] for value in (*gate.inputs, up.inputs[1]))
    if len({x.id, wg.id, wu.id}) != 3 or any(
        not _is_single_owner_float(value.type) or logical_type(value.type).dtype != out.dtype
        for value in (x, wg, wu)
    ):
        return None
    x_shape = logical_type(x.type).shape
    if len(x_shape) != 2 or not x_shape[1].is_fixed or x_shape[1].fixed_value < 64:
        return None
    if any(logical_type(w.type).shape != (out.shape[1], x_shape[1]) for w in (wg, wu)):
        return None
    return (x, wg, wu), (gate, up), extra


def preserve_paired_dense_glu_epilogues(module):
    """Keep the primitive region visible to the post-distribution fusion pass."""
    uses = Counter(value for node in module.nodes for value in node.inputs)
    protected = {value for fn in module.functions for value in (*fn.parameters, *fn.outputs)}
    scalar = set()
    for node in module.nodes:
        if node.op != "math.mul":
            continue
        parts = _paired_dense_glu(node, module.node_map, uses, protected)
        if parts is not None:
            _, (gate, up), retired = parts
            scalar.update((node.id, gate.id, up.id, *retired))
    if not scalar:
        return module
    # Give the epilogue and projections the same data placement before AutoDistribution.
    nodes = tuple(
        with_execution_mesh(
            replace(node, metadata={**node.metadata, "paired_dense_glu_candidate": True}), _TASK_MESH,
        ) if node.id in scalar else node
        for node in module.nodes
    )
    return replace(module, nodes=nodes)


@register_fusion_matcher(
    name="FusePairedDenseGLU", pattern="matmul_epilogue", root_op="math.mul", egraph=False, order=71,
)
def _match_paired_dense_glu(node: Node, node_map: Mapping[str, Node], uses: Counter[str], protected: set[str]):
    if not node.metadata.get("paired_dense_glu_candidate"):
        return None
    parts = _paired_dense_glu(node, node_map, uses, protected)
    if parts is None:
        return None
    inputs, (gate, up), extra = parts
    silu_node = Node(f"{gate.id}_silu", "math.silu", (gate.id,), gate.type)
    mul_node = Node(node.id, "math.mul", (silu_node.id, up.id), node.type)
    fused = _build_region_node(
        node.id, inputs,
        (replace(gate, metadata={}), replace(up, metadata={}), silu_node, mul_node),
        (mul_node.id,),
        pattern="matmul_epilogue",
        schedule_hint={"fusion_kind": "paired_dense_glu"},
        metadata=gate.metadata,
    )
    return fused, (gate.id, up.id, *extra), (gate, up, node), "matmul_epilogue", "paired_dense_glu"
