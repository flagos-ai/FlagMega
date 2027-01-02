# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Recognize native Q4_0 projections sharing one dynamic-FP8 SwiGLU input."""

from collections import Counter
from collections.abc import Mapping
from dataclasses import replace

from flagmega.compiler.core.rewrite.engine.fusion_registry import register_fusion_matcher
from flagmega.compiler.ops.fused.fuse_gated_blocks import _unpack_silu_mul
from flagmega.compiler.ops.fused.fuse_structured_regions import _build_region_node, _is_single_owner_float
from flagmega.ir import DType, Node, QuantizedTensorType, TensorLayout, logical_type
from flagmega.ir.fusion.op_fusion import has_ops
from flagmega.ir.schemas.execution_mesh import ExecutionMesh, with_execution_mesh


def _q4_swiglu_projection(projection, uses, protected):
    return (
        projection is not None and projection.op == "math.matmul"
        and len(projection.inputs) == 2 and uses[projection.id] == 1 and projection.id not in protected
        and not has_ops(projection.attrs)
        and not projection.attrs.get("transpose_a") and projection.attrs.get("transpose_b")
        and not projection.attrs.get("round_product")
        and projection.attrs.get("reduction_order", "relaxed") == "relaxed"
        and projection.attrs.get("activation_quantization") == "dynamic_fp8"
    )


@register_fusion_matcher(
    name="FuseQ40SwiGLU", pattern="matmul_epilogue", root_op="math.mul", order=55, egraph=False,
)
def _match_q4_0_swiglu(node: Node, node_map: Mapping[str, Node], uses: Counter[str], protected: set[str]):
    if not _is_single_owner_float(node.type):
        return None
    output = logical_type(node.type)
    if (
        output.dtype != DType.FLOAT32 or output.rank != 2 or output.layout != TensorLayout()
        or output.shape[0].value != 1
    ):
        return None
    width = output.shape[1].value
    if width is None or not 256 <= width <= 2048 or width % 64:
        return None
    unpacked = _unpack_silu_mul(node, node_map, uses, protected)
    if unpacked is None:
        return None
    gate_id, up_id, extra = unpacked
    gate, up = node_map.get(gate_id), node_map.get(up_id)
    if not _q4_swiglu_projection(gate, uses, protected) or not _q4_swiglu_projection(up, uses, protected):
        return None
    silu_op = node_map[extra[0]] if extra else next(iter(node.attrs["pre_ops"].values())).nodes[1]
    if silu_op.attrs.get("math_mode", "fast") != "fast":
        return None
    if gate.inputs[0] != up.inputs[0] or gate.inputs[1] == up.inputs[1]:
        return None
    if logical_type(gate.type) != output or logical_type(up.type) != output:
        return None
    source, gate_weight, up_weight = (node_map[i] for i in (*gate.inputs, up.inputs[1]))
    source_type = logical_type(source.type)
    if (
        not _is_single_owner_float(source.type) or source_type.dtype != DType.FLOAT32
        or source_type.rank != 2 or source_type.layout != TensorLayout()
        or source_type.shape[0].value != 1
    ):
        return None
    k = source_type.shape[1].value
    if k is None or not 512 <= k <= 4096 or k % 32:
        return None
    for weight in (gate_weight, up_weight):
        weight_type = logical_type(weight.type)
        if (
            not isinstance(weight_type, QuantizedTensorType) or weight_type.encoding.name != "q4_0"
            or weight.op != "tensors.quantize" or len(weight.inputs) != 1
        ):
            return None
        storage = logical_type(node_map[weight.inputs[0]].type)
        if (
            storage.dtype != DType.UINT8 or storage.layout != TensorLayout()
            or tuple(dim.value for dim in storage.shape) != (width, k // 32 * 18)
        ):
            return None

    silu = replace(silu_op, id=f"{node.id}.gate_silu", inputs=(gate.id,), type=gate.type, metadata={})
    product = Node(node.id, "math.mul", (silu.id, up.id), node.type)
    region = _build_region_node(
        node.id, (source, gate_weight, up_weight),
        (replace(gate, metadata={}), replace(up, metadata={}), silu, product), (product.id,),
        pattern="matmul_epilogue", schedule_hint={"fusion_kind": "q4_0_swiglu"},
        metadata={**node.metadata, "kernel_program_kind": "ordinary"},
    )
    region = with_execution_mesh(region, ExecutionMesh.dynamic())
    dead = (gate.id, up.id, *extra)
    chain = (*map(node_map.__getitem__, dead), node)
    return region, dead, chain, "matmul_epilogue", "q4_0_swiglu"


def preserve_q4_0_swiglu(module):
    """Keep matched Q4_0 SwiGLU epilogues in scalar SSA through layout planning."""
    uses = Counter(i for node in module.nodes for i in node.inputs)
    protected = {i for fn in module.functions for i in (*fn.parameters, *fn.outputs)}
    marked = set()
    for node in module.nodes:
        if node.op != "math.mul":
            continue
        match = _match_q4_0_swiglu(node, module.node_map, uses, protected)
        if match is not None:
            marked.update(n.id for n in match[2])
    if not marked:
        return module
    return replace(module, nodes=tuple(
        with_execution_mesh(
            replace(node, metadata={**node.metadata, "q4_0_swiglu_candidate": True,
                                    "kernel_program_kind": "ordinary"}),
            ExecutionMesh.dynamic(),
        ) if node.id in marked else node
        for node in module.nodes
    ))
