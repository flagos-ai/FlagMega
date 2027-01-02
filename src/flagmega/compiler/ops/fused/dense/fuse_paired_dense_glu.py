# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Recognize paired scalar BF16 projections with a SiLU product epilogue."""

from collections import Counter
from collections.abc import Mapping
from dataclasses import replace

from flagmega.compiler.core.rewrite.engine.fusion_registry import register_fusion_matcher
from flagmega.compiler.ops.fused.dense.fuse_dense_residual import projection_residual_stats_id
from flagmega.compiler.ops.fused.fuse_gated_blocks import _unpack_silu_mul
from flagmega.compiler.ops.fused.fuse_structured_regions import _build_region_node, _is_single_owner_float
from flagmega.ir.core.builder import make_node
from flagmega.ir.core.model import DistributedType, DType, Node, TensorLayout, logical_type
from flagmega.ir.fusion.op_fusion import has_ops
from flagmega.ir.schemas.execution_mesh import ExecutionMesh, node_execution_mesh, with_execution_mesh

_TASK_MESH = ExecutionMesh.dynamic()
_RMS_GLU = "rms_paired_dense_glu"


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


def _rms_shared_input(parts, nodes, uses, protected):
    (norm, gate_weight, up_weight), _, _ = parts
    if (norm.op != "nn.rms_norm" or uses[norm.id] != 2 or norm.id in protected
            or has_ops(norm.attrs) or norm.attrs.get("compute_profile", "default") != "default"
            or node_execution_mesh(norm) not in (None, ExecutionMesh.fixed(1), _TASK_MESH)
            or norm.metadata.get("kernel_program_kind") not in (None, "ordinary")):
        return None
    value, weight = map(nodes.__getitem__, norm.inputs)
    logical = logical_type(norm.type)
    if (not _is_single_owner_float(value.type) or not _is_single_owner_float(weight.type)
            or any(isinstance(item.type, DistributedType) and item.type.partial is not None for item in (value, weight))
            or value.type != norm.type or logical_type(weight.type).dtype != logical.dtype
            or any(logical_type(item.type).layout != TensorLayout() for item in (value, weight))
            or logical_type(weight.type).shape != logical.shape[1:]
            or logical.shape[1].fixed_value > 8192
            or len({value.id, weight.id, gate_weight.id, up_weight.id}) != 4):
        return None
    return norm, (value, gate_weight, up_weight, weight)


def preserve_paired_dense_glu_epilogues(module, *, rms_glu=False):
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
            if rms_glu and (norm := _rms_shared_input(parts, module.node_map, uses, protected)) is not None:
                scalar.add(norm[0].id)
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


def _rms_from_partials(norm, value, weight, stats):
    width = logical_type(value.type).shape[1].fixed_value

    def op(suffix, name, *inputs, **attrs):
        return make_node(f"{norm.id}.{suffix}", name, inputs, attrs=attrs)

    def constant(suffix, like, scalar):
        return op(suffix, "builtin.splat_const", result_type=like.type, value=scalar)

    square_sum = op("square_sum", "math.reduce_sum", stats, axes=(-1,))
    divisor = constant("width", square_sum, width)
    variance = op("variance", "math.div", square_sum, divisor)
    epsilon = constant("epsilon", variance, norm.attrs["epsilon"])
    stabilized = op("stabilized", "math.add", variance, epsilon)
    inverse = op("inverse", "math.rsqrt", stabilized)
    row_inverse = op("row_inverse", "tensors.broadcast_to", inverse, shape=(1, width))
    wide = op("wide", "tensors.cast", value, dtype="float32")
    normalized = op("normalized", "math.mul", wide, row_inverse)
    round_norm = op("round_norm", "tensors.cast", normalized, dtype="bfloat16")
    wide_weight = op("wide_weight", "tensors.cast", weight, dtype="float32")
    bias = constant("bias", wide_weight, norm.attrs["weight_bias"])
    biased = op("biased", "math.add", wide_weight, bias)
    round_weight = op("round_weight", "tensors.cast", biased, dtype="bfloat16")
    row_weight = op("row_weight", "tensors.broadcast_to", round_weight, shape=(1, width))
    scaled = make_node(norm.id, "math.mul", (round_norm, row_weight))
    return (square_sum, divisor, variance, epsilon, stabilized, inverse, row_inverse, wide,
            normalized, round_norm, wide_weight, bias, biased, round_weight, row_weight, scaled)


@register_fusion_matcher(
    name="FuseRmsPairedDenseGLU", pattern="matmul_epilogue", root_op="math.mul", egraph=False, order=70,
)
def _match_rms_paired_dense_glu(node, nodes, uses, protected):
    if not node.metadata.get("paired_dense_glu_candidate"):
        return None
    parts = _paired_dense_glu(node, nodes, uses, protected)
    if parts is None:
        return None
    rms_input = _rms_shared_input(parts, nodes, uses, protected)
    if rms_input is None:
        return None
    norm, inputs = rms_input
    if node_execution_mesh(norm) != _TASK_MESH:
        return None
    _, (gate, up), extra = parts
    body = (norm,)
    value, _, _, weight = inputs
    stats = nodes.get(projection_residual_stats_id(value.id))
    with_stats = False
    if (stats is not None and value.op == stats.op == "builtin.get_item"
            and value.inputs == stats.inputs and value.attrs["index"] == 0 and stats.attrs["index"] == 1):
        producer = nodes[value.inputs[0]]
        hint = producer.attrs.get("schedule_hint", {})
        with_stats = producer.op == "builtin.fused_region" and hint.get("fusion_kind") == "dense_projection_residual" \
            and "stats_tile" in hint
    if with_stats:
        inputs = (*inputs, stats)
        body = _rms_from_partials(norm, value, weight, stats)
    silu = Node(f"{gate.id}_silu", "math.silu", (gate.id,), gate.type)
    mul = Node(node.id, "math.mul", (silu.id, up.id), node.type)
    fused = _build_region_node(
        node.id, inputs, tuple(replace(op, metadata={}) for op in (*body, gate, up, silu, mul)),
        (node.id,), pattern="matmul_epilogue",
        schedule_hint={"fusion_kind": _RMS_GLU, "epsilon": norm.attrs["epsilon"],
                       "weight_bias": norm.attrs["weight_bias"], "with_stats": with_stats},
        metadata=gate.metadata,
    )
    return fused, (norm.id, gate.id, up.id, *extra), (norm, gate, up, node), "matmul_epilogue", _RMS_GLU
