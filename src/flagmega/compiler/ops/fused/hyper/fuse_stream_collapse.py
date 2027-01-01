# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Fuse the typed sigmoid and projection-weighted stream reduction."""

from collections import Counter
from collections.abc import Mapping
from dataclasses import replace

from flagmega.compiler.core.rewrite.engine.fusion_registry import register_fusion_matcher
from flagmega.compiler.ops.fused.fuse_hc_regions import _unpack_norm_mul_gate, _unpack_scale_reduce
from flagmega.compiler.ops.fused.fuse_structured_regions import _build_region_node, _is_single_owner_float
from flagmega.ir import QuantizedTensorType
from flagmega.ir.core.model import DType, IRModule, Node, TensorLayout, logical_type
from flagmega.ir.fusion.op_fusion import has_ops
from flagmega.ir.schemas.execution_mesh import ExecutionMesh, with_execution_mesh


def mark_hc_stream_collapse_operands(module: IRModule) -> IRModule:
    """Retain scalar storage for regions matched after distribution."""
    uses = Counter(value for node in module.nodes for value in node.inputs)
    protected = {value for function in module.functions for value in (*function.parameters, *function.outputs)}
    matched = (
        _match_hc_stream_collapse(node, module.node_map, uses, protected)
        for node in module.nodes
    )
    owned = {value for match in matched if match is not None for value in (match[0].id, *match[1])}
    if not owned:
        return module
    return replace(module, nodes=tuple(
        with_execution_mesh(
            replace(node, metadata={**node.metadata, "hc_stream_collapse_operand": True,
                                    "kernel_program_kind": "ordinary"}),
            ExecutionMesh.dynamic(),
        ) if node.id in owned else node
        for node in module.nodes
    ))


@register_fusion_matcher(name="FuseHcStreamCollapse", pattern="residual_stream_mix", egraph=False, order=30)
def _match_hc_stream_collapse(
    node: Node, node_map: Mapping[str, Node], uses: Counter[str], protected: set[str],
):
    if node.op not in ("math.scale", "math.reduce_sum") or not _is_single_owner_float(node.type):
        return None
    unpacked = _unpack_scale_reduce(node, node_map, uses, protected)
    if unpacked is None:
        return None
    reduction, scale_node, _, stream_scale, dead = unpacked
    if tuple(reduction.attrs.get("axes", ())) != (1,) or reduction.attrs.get("keep_dims", False):
        return None
    mul = node_map.get(reduction.inputs[0])
    if mul is None or uses[mul.id] != 1 or mul.id in protected:
        return None
    parts = _unpack_norm_mul_gate(mul, node_map, uses, protected, require_dense_projection=False)
    if parts is None:
        return None
    norm, gate, sigmoid, reshape = parts
    norm_t, gate_t, out_t = (logical_type(value.type) for value in (norm, gate, node))
    if (
        len({norm.id, gate.id}) != 2
        or not _is_single_owner_float(norm.type)
        or not _is_single_owner_float(gate.type)
        or norm_t.dtype != gate_t.dtype or gate_t.dtype != DType.FLOAT32
        or out_t.dtype != DType.FLOAT32 or norm_t.rank != 3 or gate_t.rank != 2
        or not norm_t.shape[1].is_fixed or not norm_t.shape[2].is_fixed
        or norm_t.shape[1].fixed_value > 8 or norm_t.shape[2].fixed_value < 256
        or any(value.layout != TensorLayout() for value in (norm_t, gate_t, out_t))
        or tuple(out_t.shape) != (norm_t.shape[0], norm_t.shape[2])
        or tuple(gate_t.shape) != (norm_t.shape[0], norm_t.shape[1] * norm_t.shape[2])
    ):
        return None
    if sigmoid is None:
        sigmoid = Node(f"{reshape.id}_sigmoid", "math.sigmoid", (reshape.id,), reshape.type)
        gate_body = (replace(reshape, metadata={}), sigmoid)
        new_mul = replace(mul, inputs=(norm.id, sigmoid.id), attrs={}, metadata={})
        dead.extend((reshape.id, mul.id))
    else:
        gate_body = (replace(sigmoid, metadata={}), replace(reshape, metadata={}))
        new_mul = replace(mul, metadata={})
        dead.extend((sigmoid.id, reshape.id, mul.id))
    if scale_node is None:
        new_reduction = replace(reduction, id=f"{node.id}_sum", attrs={
            key: val for key, val in reduction.attrs.items() if key != "post_ops"
        }, metadata={})
        new_scale = Node(node.id, "math.scale", (new_reduction.id,), node.type, attrs={"scale": stream_scale})
    else:
        new_reduction = replace(reduction, metadata={})
        new_scale = replace(scale_node, metadata={})
    fused = _build_region_node(
        node.id, (norm, gate), (*gate_body, new_mul, new_reduction, new_scale), (node.id,),
        pattern="residual_stream_mix",
        schedule_hint={"fusion_kind": "hc_stream_collapse", "stream_scale": stream_scale},
        metadata=node.metadata,
    )
    chain = tuple(node_map[nid] for nid in (*dead, node.id))
    fused = with_execution_mesh(fused, ExecutionMesh.dynamic())
    return fused, tuple(dead), chain, "residual_stream_mix", "hc_stream_collapse"


@register_fusion_matcher(name="FusePackedHcStreamCollapse", pattern="residual_stream_mix", egraph=False, order=27)
def _match_packed_hc_stream_collapse(node, nodes, uses, protected):
    match = _match_hc_stream_collapse(node, nodes, uses, protected)
    if match is None:
        return None
    collapse, retired, chain, pattern, _ = match
    norm, projection = (nodes[value] for value in collapse.inputs)
    if (
        projection.op != "math.matmul" or has_ops(projection.attrs)
        or uses[projection.id] != 1 or projection.id in protected
        or projection.attrs.get("transpose_a") or not projection.attrs.get("transpose_b")
        or projection.attrs.get("activation_quantization") != "ggml_q8_1_fp32"
    ):
        return None
    head, packed_weight = (nodes[value] for value in projection.inputs)
    weight_type = logical_type(packed_weight.type)
    head_type = logical_type(head.type)
    width = logical_type(node.type).shape[-1].fixed_value
    if (
        not isinstance(weight_type, QuantizedTensorType) or weight_type.encoding.name != "iq4_xs"
        or packed_weight.op != "tensors.quantize" or len(packed_weight.inputs) != 1
        or head_type.rank != 2 or head_type.dtype != DType.FLOAT32 or head_type.layout != TensorLayout()
        or head_type.shape[-1].fixed_value != 256
        or width % 4 or len({norm.id, head.id, packed_weight.id}) != 3
    ):
        return None
    body = collapse.attrs["region"]
    projection_body = (replace(projection, metadata={}), *(n for n in body.nodes if n.op != "builtin.var"))
    hint = {**collapse.attrs["schedule_hint"], "fusion_kind": "packed_hc_stream_collapse"}
    fused = _build_region_node(
        node.id, (norm, head, packed_weight), projection_body, (node.id,),
        pattern=pattern, schedule_hint=hint, metadata=node.metadata,
    )
    return with_execution_mesh(fused, ExecutionMesh.dynamic()), (*retired, projection.id), (
        projection, *chain
    ), pattern, "packed_hc_stream_collapse"
