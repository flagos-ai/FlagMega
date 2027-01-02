# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Preserve the typed rounding boundary of a dense projection residual."""

from collections import Counter
from dataclasses import replace

from flagmega.compiler.core.rewrite.engine.fusion_registry import register_fusion_matcher
from flagmega.compiler.ops.fused.fuse_structured_regions import _build_region_node, _is_single_owner_float
from flagmega.ir import DistributedType, DType, Node, TensorLayout, logical_type
from flagmega.ir.core.builder import make_node
from flagmega.ir.fusion.op_fusion import has_ops
from flagmega.ir.schemas.execution_mesh import ExecutionMesh, node_execution_mesh, with_execution_mesh

_TASK_MESH = ExecutionMesh.dynamic()
_LOCAL_MESHES = (None, ExecutionMesh.fixed(1), _TASK_MESH)
_KIND = "dense_projection_residual"
_RESIDUAL_STATS_TILE = 4


def _scalar_bf16(node):
    if (not _is_single_owner_float(node.type)
            or isinstance(node.type, DistributedType) and node.type.partial is not None):
        return False
    tensor = logical_type(node.type)
    return tensor.dtype == DType.BFLOAT16 and tensor.layout == TensorLayout()


def _projection_residual(node, nodes, uses, protected):
    if (node.op != "math.add" or node.attrs or not _scalar_bf16(node)
            or node_execution_mesh(node) not in _LOCAL_MESHES
            or node.metadata.get("kernel_program_kind") not in (None, "ordinary")):
        return None
    out = logical_type(node.type)
    if (out.rank != 2 or out.shape[0].value != 1
            or not out.shape[1].is_fixed or out.shape[1].fixed_value < 4):
        return None
    for index, value in enumerate(node.inputs):
        projection = nodes[value]
        residual = nodes[node.inputs[1 - index]]
        if (projection.op != "math.matmul" or projection.type != node.type or residual.type != node.type
                or uses[projection.id] != 1 or projection.id in protected
                or projection.metadata.get("kernel_program_kind") != "ordinary"
                or node_execution_mesh(projection) != _TASK_MESH
                or has_ops(projection.attrs) or projection.attrs.get("transpose_a")
                or not projection.attrs.get("transpose_b") or projection.attrs.get("round_product")
                or projection.attrs.get("reduction_order", "relaxed") != "relaxed"
                or projection.attrs.get("activation_quantization")):
            continue
        source, weight = (nodes[operand] for operand in projection.inputs)
        operands = (source, weight, residual)
        if len({operand.id for operand in operands}) != len(operands) or not all(map(_scalar_bf16, operands)):
            continue
        shape = logical_type(source.type).shape
        if (len(shape) == 2 and shape[0] == out.shape[0] and shape[1].is_fixed and shape[1].fixed_value >= 64
                and logical_type(weight.type).shape == (out.shape[1], shape[1])):
            return operands, projection, index == 1
    return None


def preserve_dense_projection_residuals(module):
    """Assign the projection and its residual to one mesh before AutoDistribution."""
    uses = Counter(value for node in module.nodes for value in node.inputs)
    protected = {value for fn in module.functions for value in (*fn.parameters, *fn.outputs)}
    candidates = set()
    norm_inputs = {
        node.inputs[0] for node in module.nodes
        if node.op == "nn.rms_norm" and node.metadata.get("paired_dense_glu_candidate")
    }
    stats_roots = set()
    for node in module.nodes:
        parts = _projection_residual(node, module.node_map, uses, protected)
        if parts is not None:
            _, projection, _ = parts
            candidates.update((projection.id, node.id))
            if node.id in norm_inputs and logical_type(node.type).shape[1].fixed_value % _RESIDUAL_STATS_TILE == 0:
                stats_roots.add(node.id)
    if not candidates:
        return module
    return replace(module, nodes=tuple(
        with_execution_mesh(
            replace(node, metadata={**node.metadata, "dense_projection_residual_candidate": True,
                                    **({"dense_projection_stats": True} if node.id in stats_roots else {})}),
            _TASK_MESH,
        ) if node.id in candidates else node
        for node in module.nodes
    ))


@register_fusion_matcher(
    name="FuseDenseProjectionResidual", pattern="matmul_epilogue", root_op="math.add", egraph=False, order=72,
)
def _match_dense_projection_residual(node, nodes, uses, protected):
    if not node.metadata.get("dense_projection_residual_candidate"):
        return None
    parts = _projection_residual(node, nodes, uses, protected)
    if parts is None:
        return None
    operands, projection, residual_first = parts
    fused = _build_region_node(
        node.id, operands, (replace(projection, metadata={}), replace(node, metadata={})), (node.id,),
        pattern="matmul_epilogue",
        schedule_hint={"fusion_kind": _KIND, "transpose_b": True, "residual_first": residual_first},
        metadata=projection.metadata,
    )
    return fused, (projection.id,), (projection, node), "matmul_epilogue", _KIND


def projection_residual_stats_id(node_id):
    return f"{node_id}.projection_stats_partials"


@register_fusion_matcher(
    name="FuseDenseProjectionResidualStats", pattern="matmul_epilogue", root_op="math.add",
    egraph=False, multi_output=True, order=72,
)
def _match_dense_projection_residual_stats(node, nodes, uses, protected):
    if not node.metadata.get("dense_projection_stats"):
        return None
    parts = _projection_residual(node, nodes, uses, protected)
    if parts is None:
        return None
    operands, projection, residual_first = parts
    width = logical_type(node.type).shape[1].fixed_value
    if width % _RESIDUAL_STATS_TILE:
        return None
    fused_id = f"{node.id}.projection_stats"
    stats_id = projection_residual_stats_id(node.id)
    if fused_id in nodes or stats_id in nodes:
        return None
    result = replace(node, metadata={})
    wide = make_node(f"{node.id}.f32", "tensors.cast", (result,), attrs={"dtype": "float32"})
    squares = make_node(f"{node.id}.squares", "math.mul", (wide, wide))
    grouped = make_node(f"{node.id}.square_tiles", "tensors.reshape", (squares,), attrs={
        "shape": (1, width // _RESIDUAL_STATS_TILE, _RESIDUAL_STATS_TILE),
    })
    stats = make_node(stats_id, "math.reduce_sum", (grouped,), attrs={"axes": (-1,), "keep_dims": False})
    fused = _build_region_node(
        fused_id, operands, (replace(projection, metadata={}), result, wide, squares, grouped, stats),
        (result.id, stats.id), pattern="matmul_epilogue", metadata=projection.metadata,
        schedule_hint={"fusion_kind": _KIND, "transpose_b": True, "residual_first": residual_first,
                       "stats_tile": _RESIDUAL_STATS_TILE},
    )
    return (
        (fused, Node(node.id, "builtin.get_item", (fused.id,), node.type, attrs={"index": 0}),
         Node(stats_id, "builtin.get_item", (fused.id,), stats.type, attrs={"index": 1})),
        (projection.id,), (projection, node), "matmul_epilogue", _KIND,
    )
