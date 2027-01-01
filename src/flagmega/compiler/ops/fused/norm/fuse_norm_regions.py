# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""High-level normalization epilogue and RoPE fusion matchers."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from dataclasses import replace

from flagmega.compiler.core.rewrite.engine.fusion_registry import register_fusion_matcher
from flagmega.compiler.ops.fused.fuse_structured_regions import (
    _MAX_SINGLE_PASS_NORM_DIM,
    _build_region_node,
    _is_single_owner_float,
    _widened_norm_source,
)
from flagmega.ir import DType, IRModule, Node, logical_type
from flagmega.ir.core.model import DistributedType
from flagmega.ir.fusion.op_fusion import has_ops
from flagmega.ir.ops.tensors.slice import Slice
from flagmega.ir.types.distributed_inference import all_broadcast
from flagmega.ir.types.distributed_type import SBPBroadCast


@register_fusion_matcher(name="FuseNormRope", pattern="norm_rope", root_op="nn.rope", order=18)
def _match_norm_rope(node: Node, node_map: Mapping[str, Node], uses: Counter[str], protected: set[str]):
    if has_ops(node.attrs) or not _is_single_owner_float(node.type):
        return None
    post_cast: Node | None = None
    rope = node
    if node.op == "tensors.cast":
        cand = node_map.get(node.inputs[0])
        if (
            cand is None or cand.op != "nn.rope" or has_ops(cand.attrs)
            or uses[cand.id] != 1 or cand.id in protected or not _is_single_owner_float(cand.type)
        ):
            return None
        post_cast, rope = node, cand
    elif node.op != "nn.rope":
        return None
    pre_cast: Node | None = None
    inp0, table = node_map.get(rope.inputs[0]), node_map.get(rope.inputs[1])
    if (
        inp0 is not None and inp0.op == "tensors.cast" and not has_ops(inp0.attrs)
        and uses[inp0.id] == 1 and inp0.id not in protected and _is_single_owner_float(inp0.type)
    ):
        pre_cast = inp0
        norm = node_map.get(pre_cast.inputs[0])
    else:
        norm = inp0
    if (
        norm is None or table is None or norm.op != "nn.rms_norm" or has_ops(norm.attrs)
        or uses[norm.id] != 1 or norm.id in protected or not _is_single_owner_float(norm.type)
    ):
        return None
    norm_t, rope_t, table_t = logical_type(norm.type), logical_type(rope.type), logical_type(table.type)
    interleaved = bool(rope.attrs.get("interleaved", False))
    if (
        norm_t.rank != 3 or not norm_t.shape[1].is_fixed or not norm_t.shape[2].is_fixed
        or norm_t.shape[2].fixed_value > _MAX_SINGLE_PASS_NORM_DIM
        or not table_t.shape[2].is_fixed
    ):
        return None
    head_dim = norm_t.shape[2].fixed_value
    rotary_dim = table_t.shape[2].fixed_value * 2
    if rotary_dim <= 0 or rotary_dim > head_dim or (interleaved and rotary_dim != head_dim):
        return None
    val, w = node_map[norm.inputs[0]], node_map[norm.inputs[1]]
    chain = []
    widened_source = _widened_norm_source(val, node_map, uses, protected)
    if widened_source is not None:
        chain.append(val)
        val = widened_source
    if len({val.id, w.id, table.id}) != 3:
        return None
    chain.append(norm)
    if pre_cast is not None:
        chain.append(pre_cast)
    chain.append(rope)
    if post_cast is not None:
        chain.append(post_cast)
    body = tuple(replace(item, metadata={}) for item in chain)
    dead = tuple(item.id for item in chain[:-1])
    rope_in_dtype = logical_type(pre_cast.type).dtype.value if pre_cast is not None else norm_t.dtype.value
    fused = _build_region_node(
        node.id, (val, w, table), body, (node.id,),
        pattern="norm_rope",
        schedule_hint={
            "fusion_kind": "norm_rope",
            "epsilon": float(norm.attrs.get("epsilon", 0.0)),
            "weight_bias": float(norm.attrs.get("weight_bias", 0.0)),
            "interleaved": interleaved,
            "round_products": bool(rope.attrs.get("round_products", False)),
            "rotary_dim": rotary_dim,
            "norm_dtype": norm_t.dtype.value,
            "rope_in_dtype": rope_in_dtype,
            "rope_out_dtype": rope_t.dtype.value,
        },
        metadata=node.metadata,
    )
    return fused, dead, tuple(chain), "norm_rope", "norm_rope"


def norm_rope_chains(module: IRModule) -> tuple[tuple[Node, ...], ...]:
    """Find the chains that can share an execution owner before distribution."""
    nodes = module.node_map
    uses = Counter(inp for node in module.nodes for inp in node.inputs)
    protected = {value for fn in module.functions for value in (*fn.parameters, *fn.outputs)}
    return tuple(
        match[2] for node in module.nodes if node.op in {"nn.rope", "tensors.cast"}
        if (match := _match_norm_rope(node, nodes, uses, protected)) is not None
    )


def _single_bf16_store(node):
    post = node.attrs.get("post_ops", ())
    if node.attrs.get("pre_ops") or len(post) != 1:
        return False
    body = post[0]
    if len(body.nodes) != 2:
        return False
    param, cast = body.nodes
    return (
        cast.op == "tensors.cast" and cast.inputs == (param.id,) and body.output == cast.id
        and logical_type(param.type).dtype == DType.FLOAT32
        and logical_type(cast.type).dtype == DType.BFLOAT16 and not has_ops(cast.attrs)
    )


@register_fusion_matcher(
    name="FuseCooperativeSplitHalfNormRope", pattern="norm_rope", root_op="math.add", egraph=False, order=19,
)
def _match_cooperative_split_half_norm_rope(
    node: Node, node_map: Mapping[str, Node], uses: Counter[str], protected: set[str],
):
    if (
        node.op != "math.add" or not isinstance(node.type, DistributedType)
        or node.type.placement.physical_level_size("b") < 2 or node.type.partial is not None
        or not _single_bf16_store(node)
    ):
        return None
    result = logical_type(node.type)
    if (
        result.rank != 3 or result.dtype != DType.BFLOAT16 or result.shape[0].fixed_value != 1
        or not all(axis.is_fixed for axis in result.shape)
    ):
        return None
    width = result.shape[2].fixed_value
    if width < 32 or width > 512 or width & (width - 1):
        return None
    prod0, prod1 = (node_map[item] for item in node.inputs)
    if any(op.op != "math.mul" or has_ops(op.attrs) for op in (prod0, prod1)):
        return None
    cos, sin = (node_map[item.inputs[1]] for item in (prod0, prod1))
    chain = [prod0, prod1, node]

    def strip_views(item):
        while item.op == "distributed.sharded_view":
            chain.append(item)
            item = node_map[item.inputs[0]]
        return item

    prefix, rotated = (strip_views(node_map[item.inputs[0]]) for item in (prod0, prod1))
    if any(
        item.op != "tensors.concat" or len(item.inputs) != 2 or item.attrs["axis"] not in (-1, 2)
        or has_ops(item.attrs) for item in (prefix, rotated)
    ):
        return None
    left, right = (node_map[item] for item in prefix.inputs)
    neg_right = node_map[rotated.inputs[0]]
    if (
        rotated.inputs[1] != left.id or neg_right.op != "math.scale" or neg_right.inputs != (right.id,)
        or neg_right.attrs["scale"] != -1.0 or has_ops(neg_right.attrs)
        or left.op != "tensors.slice" or right.op != "tensors.slice"
        or left.inputs != right.inputs or any(has_ops(item.attrs) for item in (left, right))
    ):
        return None
    norm = node_map[left.inputs[0]]
    norm_t = logical_type(norm.type)
    if (
        norm.op != "nn.rms_norm" or has_ops(norm.attrs)
        or norm.attrs.get("compute_profile", "default") != "default"
        or norm_t.dtype != DType.FLOAT32 or norm_t.shape != result.shape
    ):
        return None
    half = width // 2
    if (
        Slice.ranges(norm_t, Slice.normalize_attrs(left.attrs)) != ((2, range(half)),)
        or Slice.ranges(norm_t, Slice.normalize_attrs(right.attrs)) != ((2, range(half, width)),)
    ):
        return None
    cast, weight = (node_map[item] for item in norm.inputs)
    if cast.op != "tensors.cast" or logical_type(cast.type) != norm_t or has_ops(cast.attrs):
        return None
    value = node_map[cast.inputs[0]]
    if (
        logical_type(value.type) != result or not isinstance(value.type, DistributedType)
        or value.type.placement != node.type.placement or value.type.partial is not None
        or value.type.axis_policies[:2] != node.type.axis_policies[:2]
        or not isinstance(value.type.axis_policies[2], SBPBroadCast)
    ):
        return None
    for coeff in (cos, sin):
        coeff_t = logical_type(coeff.type)
        if (
            coeff_t.shape != result.shape or coeff_t.dtype != DType.FLOAT32
            or not isinstance(coeff.type, DistributedType) or coeff.type.partial is not None
            or coeff.type.placement != node.type.placement or coeff.type.axis_policies != node.type.axis_policies
        ):
            return None
    weight_t = logical_type(weight.type)
    if (
        weight_t.rank != 1 or weight_t.shape[0].fixed_value != width or weight_t.dtype != DType.FLOAT32
        or isinstance(weight.type, DistributedType)
        and (weight.type.partial is not None or not isinstance(weight.type.axis_policies[0], SBPBroadCast))
    ):
        return None
    body_ids = {item.id for item in (*chain, prefix, rotated, left, right, neg_right, cast, norm)}
    body = tuple(item for item in node_map.values() if item.id in body_ids)
    inner_uses = Counter(operand for item in body for operand in item.inputs)
    dead = tuple(item.id for item in body if item.id != node.id)
    if any(item in protected or uses[item] != inner_uses[item] for item in dead):
        return None
    outer = (value, weight, cos, sin)
    if len({item.id for item in outer}) != 4:
        return None
    fused = _build_region_node(
        node.id, outer, tuple(replace(item, metadata={}) for item in body), (node.id,),
        pattern="norm_rope",
        schedule_hint={
            "fusion_kind": "cooperative_split_half_norm_rope",
            "epsilon": norm.attrs["epsilon"], "weight_bias": norm.attrs.get("weight_bias", 1.0),
        },
        metadata=node.metadata,
    )
    return fused, dead, body, "norm_rope", "cooperative_split_half_norm_rope"


@register_fusion_matcher(
    name="FuseCooperativeRmsNormCast", pattern="norm_epilogue", root_op="tensors.cast", order=21,
)
def _match_cooperative_rms_norm_cast(node: Node, node_map: Mapping[str, Node], uses: Counter[str], protected: set[str]):
    ty = node.type
    if (
        node.op != "tensors.cast" or has_ops(node.attrs) or not isinstance(ty, DistributedType)
        or ty.placement.physical_level_size("b") < 2 or ty.partial is not None or not all_broadcast(ty)
        or ty.tensor.dtype != DType.BFLOAT16 or ty.tensor.rank != 2 or ty.tensor.shape[0].fixed_value != 1
        or not ty.tensor.shape[1].is_fixed or ty.tensor.shape[1].fixed_value > _MAX_SINGLE_PASS_NORM_DIM
    ):
        return None
    norm = node_map[node.inputs[0]]
    if (
        norm.op != "nn.rms_norm" or uses[norm.id] != 1 or norm.id in protected or has_ops(norm.attrs)
        or norm.attrs.get("compute_profile", "default") != "default"
        or not isinstance(norm.type, DistributedType) or not all_broadcast(norm.type)
        or logical_type(norm.type).dtype != DType.FLOAT32
    ):
        return None
    value, weight = (node_map[name] for name in norm.inputs)
    if (
        value.id == weight.id or logical_type(value.type).dtype != DType.FLOAT32
        or logical_type(weight.type).dtype != DType.FLOAT32
    ):
        return None
    chain = (norm, node)
    fused = _build_region_node(
        node.id, (value, weight), tuple(replace(item, metadata={}) for item in chain), (node.id,),
        pattern="norm_epilogue",
        schedule_hint={
            "fusion_kind": "cooperative_rms_norm_cast",
            "epsilon": norm.attrs["epsilon"],
            "weight_bias": norm.attrs.get("weight_bias", 1.0),
            "fp32_scale_mul": True,
        },
        metadata=norm.metadata,
    )
    return fused, (norm.id,), chain, "norm_epilogue", "cooperative_rms_norm_cast"
