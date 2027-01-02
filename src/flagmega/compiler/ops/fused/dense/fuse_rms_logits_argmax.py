# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Fuse final RMSNorm, dense vocabulary projection, FP32 logits cast, and greedy argmax."""

from collections import Counter
from dataclasses import replace

from flagmega.compiler.core.rewrite.engine.fusion_registry import register_fusion_matcher
from flagmega.compiler.ops.fused.fuse_structured_regions import _build_region_node, _is_single_owner_float
from flagmega.ir import DistributedType, DType, Node, TensorLayout, logical_type
from flagmega.ir.fusion.op_fusion import has_ops
from flagmega.ir.schemas.execution_mesh import ExecutionMesh, node_execution_mesh, with_execution_mesh

_OWNER = ExecutionMesh.fixed(1)
_TASK_MESH = ExecutionMesh.dynamic()
_KIND = "rms_dense_logits_argmax"


def _allowed_mesh(node: Node) -> bool:
    mesh = node_execution_mesh(node)
    return mesh is None or mesh == _TASK_MESH or mesh.fixed_size == 1


def _scalar_bf16(node: Node) -> bool:
    if (
        not _is_single_owner_float(node.type)
        or isinstance(node.type, DistributedType) and node.type.partial is not None
    ):
        return False
    tensor = logical_type(node.type)
    return tensor.dtype == DType.BFLOAT16 and tensor.layout == TensorLayout()


def _match_chain(node: Node, nodes, uses: Counter[str], protected: set[str]):
    if (
        node.op != "nn.greedy_sample"
        or has_ops(node.attrs)
        or len(node.inputs) != 1
        or not _allowed_mesh(node)
        or node.metadata.get("kernel_program_kind") not in (None, "ordinary")
    ):
        return None
    token_t = logical_type(node.type)
    if token_t.rank != 1 or token_t.shape[0].value != 1 or token_t.dtype != DType.INT32:
        return None
    logits = nodes.get(node.inputs[0])
    if (
        logits is None
        or logits.op != "tensors.cast"
        or has_ops(logits.attrs)
        or not _allowed_mesh(logits)
        or logits.metadata.get("kernel_program_kind") not in (None, "ordinary")
    ):
        return None
    logits_t = logical_type(logits.type)
    if (
        logits_t.dtype != DType.FLOAT32
        or logits_t.layout != TensorLayout()
        or logits_t.rank != 2
        or logits_t.shape[0].value != 1
        or not logits_t.shape[1].is_fixed
    ):
        return None
    vocab = logits_t.shape[1].fixed_value
    if vocab < 4096 or vocab % 8 != 0:
        return None
    proj = nodes.get(logits.inputs[0])
    if (
        proj is None
        or proj.op != "math.matmul"
        or uses[proj.id] != 1
        or proj.id in protected
        or not _scalar_bf16(proj)
        or has_ops(proj.attrs)
        or proj.attrs.get("transpose_a")
        or not proj.attrs.get("transpose_b")
        or proj.attrs.get("round_product")
        or proj.attrs.get("reduction_order", "relaxed") != "relaxed"
        or proj.attrs.get("activation_quantization")
        or not _allowed_mesh(proj)
        or proj.metadata.get("kernel_program_kind") not in (None, "ordinary")
    ):
        return None
    norm = nodes.get(proj.inputs[0])
    weight = nodes.get(proj.inputs[1])
    if (
        norm is None
        or weight is None
        or norm.op != "nn.rms_norm"
        or uses[norm.id] != 1
        or norm.id in protected
        or not _scalar_bf16(norm)
        or not _scalar_bf16(weight)
        or has_ops(norm.attrs)
        or norm.attrs.get("compute_profile", "default") != "default"
        or not _allowed_mesh(norm)
        or norm.metadata.get("kernel_program_kind") not in (None, "ordinary")
    ):
        return None
    hidden = nodes.get(norm.inputs[0])
    norm_weight = nodes.get(norm.inputs[1])
    if hidden is None or norm_weight is None or not _scalar_bf16(hidden) or not _scalar_bf16(norm_weight):
        return None
    hidden_t = logical_type(hidden.type)
    if (
        hidden_t.rank != 2
        or hidden_t.shape[0].value != 1
        or not hidden_t.shape[1].is_fixed
    ):
        return None
    k = hidden_t.shape[1].fixed_value
    if k < 256 or k > 8192 or k % 256 != 0:
        return None
    if (
        logical_type(norm.type) != hidden_t
        or logical_type(norm_weight.type).shape != (hidden_t.shape[1],)
        or logical_type(weight.type).shape != (logits_t.shape[1], hidden_t.shape[1])
        or logical_type(proj.type).shape != logits_t.shape
        or len({hidden.id, norm_weight.id, weight.id}) != 3
    ):
        return None
    return (hidden, norm_weight, weight), (norm, proj, logits, node)


def preserve_rms_dense_logits_argmax(module):
    """Pin the final RMSNorm + LM-head + FP32 logits + argmax chain onto one ordinary owner."""
    uses = Counter(value for node in module.nodes for value in node.inputs)
    protected = {value for fn in module.functions for value in (*fn.parameters, *fn.outputs)}
    candidates = set()
    for node in module.nodes:
        if node.op != "nn.greedy_sample":
            continue
        matched = _match_chain(node, module.node_map, uses, protected)
        if matched is not None:
            _, chain = matched
            candidates.update(item.id for item in chain)
    if not candidates:
        return module
    return replace(module, nodes=tuple(
        with_execution_mesh(
            replace(
                node,
                metadata={
                    **node.metadata,
                    "kernel_program_kind": "ordinary",
                    "rms_dense_logits_argmax_candidate": True,
                },
            ),
            _OWNER,
        ) if node.id in candidates else node
        for node in module.nodes
    ))


@register_fusion_matcher(
    name="FuseRmsDenseLogitsArgmax",
    pattern="matmul_epilogue",
    root_op="nn.greedy_sample",
    egraph=False,
    multi_output=True,
    order=69,
)
def _match_rms_dense_logits_argmax(node: Node, nodes, uses: Counter[str], protected: set[str]):
    if not node.metadata.get("rms_dense_logits_argmax_candidate"):
        return None
    matched = _match_chain(node, nodes, uses, protected)
    if matched is None:
        return None
    operands, (norm, proj, logits, greedy) = matched
    fused_id = f"{greedy.id}.rms_dense_logits_argmax"
    if fused_id in nodes:
        return None
    body = tuple(replace(item, metadata={}) for item in (norm, proj, logits, greedy))
    fused = _build_region_node(
        fused_id,
        operands,
        body,
        (logits.id, greedy.id),
        pattern="matmul_epilogue",
        schedule_hint={
            "fusion_kind": _KIND,
            "epsilon": float(norm.attrs["epsilon"]),
            "weight_bias": float(norm.attrs.get("weight_bias", 0.0)),
            "round_bf16": True,
        },
        metadata=greedy.metadata,
    )
    return (
        (
            fused,
            Node(logits.id, "builtin.get_item", (fused.id,), logits.type, attrs={"index": 0}),
            Node(greedy.id, "builtin.get_item", (fused.id,), greedy.type, attrs={"index": 1}),
        ),
        (norm.id, proj.id, logits.id),
        (norm, proj, logits, greedy),
        "matmul_epilogue",
        _KIND,
    )
