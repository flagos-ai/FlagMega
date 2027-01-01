# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Form the BF16 singleton QKV projection, RoPE and cache update region."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from dataclasses import replace
from math import prod

from flagmega.compiler.core.rewrite.engine.fusion_registry import register_fusion_matcher
from flagmega.compiler.ops.fused.fuse_structured_regions import _MAX_SINGLE_PASS_NORM_DIM, _build_region_node
from flagmega.ir import DType, Node, RefType, TensorType, VectorType, logical_type
from flagmega.ir.core.model import DistributedType
from flagmega.ir.fusion.op_fusion import has_ops
from flagmega.ir.ops.tensors.slice import Slice
from flagmega.ir.schemas.states.paged_attention import paged_attention_state_config_from_type
from flagmega.ir.types.distributed_inference import all_broadcast
from flagmega.ir.types.distributed_type import SBPBroadCast

_LAYOUT = ("seq", "head", "dim")


def _shape(node: Node, dtype: DType | VectorType) -> tuple[int, ...] | None:
    value = logical_type(node.type)
    if (
        not isinstance(value, TensorType) or value.dtype != dtype
        or not all(dim.is_fixed for dim in value.shape)
        or isinstance(node.type, DistributedType) and prod(node.type.placement.hierarchy) != 1
    ):
        return None
    return tuple(dim.fixed_value for dim in value.shape)


def _projection_path(
    packed: Node, nodes: Mapping[str, Node], heads: int, head_dim: int, lanes: int, *, rotate: bool,
):
    chain = []

    def source(node):
        while node.op == "distributed.sharded_view":
            chain.append(node)
            node = nodes[node.inputs[0]]
        return node

    vec_dtype = VectorType(DType.BFLOAT16, (lanes,))
    if _shape(packed, vec_dtype) != (1, heads, head_dim // lanes):
        return None
    repack = source(packed)
    if repack.op != "tensors.repack":
        return None
    chain.append(repack)
    values = source(nodes[repack.inputs[0]])
    if _shape(values, DType.BFLOAT16) != (1, heads, head_dim):
        return None
    table = None
    if rotate:
        if (values.op != "nn.rope" or values.attrs.get("interleaved", False)
                or values.attrs.get("round_products", False)):
            return None
        chain.append(values)
        table = nodes[values.inputs[1]]
        if _shape(table, DType.FLOAT32) != (1, 2, head_dim // 2):
            return None
        values = source(nodes[values.inputs[0]])
    if values.op != "tensors.reshape" or _shape(values, DType.BFLOAT16) != (1, heads, head_dim):
        return None
    chain.append(values)
    projection = source(nodes[values.inputs[0]])
    if (
        projection.op != "math.matmul" or projection.attrs.get("transpose_a", False)
        or not projection.attrs.get("transpose_b", False) or projection.attrs.get("round_product", False)
        or projection.attrs.get("reduction_order", "relaxed") != "relaxed"
        or projection.attrs.get("activation_quantization", "none") != "none"
        or _shape(projection, DType.BFLOAT16) != (1, heads * head_dim)
    ):
        return None
    chain.append(projection)
    if any(has_ops(item.attrs) for item in chain):
        return None
    return projection, table, tuple(chain)


def _cache_update(node: Node, kind: str, layer_id: str, nodes: Mapping[str, Node]) -> bool:
    return (
        node.op == "nn.update_paged_attention_kv_cache" and node.attrs["cache_kind"] == kind
        and tuple(node.attrs["layout"]) == _LAYOUT and node.inputs[2] == layer_id and not has_ops(node.attrs)
        and nodes[node.inputs[3]].op == "builtin.scalar_const"
        and nodes[node.inputs[3]].attrs["value"] is False
    )


@register_fusion_matcher(
    name="FuseSingletonQkvCache", pattern="attention_epilogue", root_op="nn.paged_attention",
    multi_output=True, egraph=False, order=24,
)
def _match_singleton_qkv_cache(node: Node, node_map: Mapping[str, Node], uses: Counter[str], protected: set[str]):
    if (
        node.op != "nn.paged_attention" or len(node.inputs) != 3 or tuple(node.attrs["layout"]) != _LAYOUT
        or node.metadata.get("kernel_program_kind") != "ordinary"
    ):
        return None
    query, value_update, layer = (node_map[name] for name in node.inputs)
    if not _cache_update(value_update, "value", layer.id, node_map):
        return None
    value, key_update = (node_map[name] for name in value_update.inputs[:2])
    if not _cache_update(key_update, "key", layer.id, node_map):
        return None
    key, state = (node_map[name] for name in key_update.inputs[:2])
    state_type = logical_type(state.type)
    if not isinstance(state_type, RefType) or state_type.name != "paged_attention_kv_cache":
        return None
    cfg = paged_attention_state_config_from_type(state_type)
    if (
        not cfg.is_singleton_ragged or cfg.cache_dtype != DType.BFLOAT16 or cfg.kv_quant or cfg.pooled_ratio
        or cfg.head_dim not in (64, 128) or cfg.lanes <= 1 or state_type != cfg.ref_type
    ):
        return None
    query_type = logical_type(query.type)
    if not isinstance(query_type, TensorType) or query_type.rank != 3 or not query_type.shape[1].is_fixed:
        return None
    query_heads = query_type.shape[1].fixed_value
    q_path = _projection_path(query, node_map, query_heads, cfg.head_dim, cfg.lanes, rotate=True)
    k_path = _projection_path(key, node_map, cfg.num_kv_heads, cfg.head_dim, cfg.lanes, rotate=True)
    v_path = _projection_path(value, node_map, cfg.num_kv_heads, cfg.head_dim, cfg.lanes, rotate=False)
    if q_path is None or k_path is None or v_path is None:
        return None
    q_proj, table, q_chain = q_path
    k_proj, key_table, k_chain = k_path
    v_proj, _, v_chain = v_path
    if key_table.id != table.id or not q_proj.inputs[0] == k_proj.inputs[0] == v_proj.inputs[0]:
        return None
    hidden = node_map[q_proj.inputs[0]]
    hidden_shape = _shape(hidden, DType.BFLOAT16)
    if (not hidden_shape or len(hidden_shape) != 2 or hidden_shape[0] != 1
            or hidden_shape[1] < 256 or hidden_shape[1] % 256):
        return None
    weights = tuple(node_map[p.inputs[1]] for p in (q_proj, k_proj, v_proj))
    if any(
        _shape(weight, DType.BFLOAT16) != (heads * cfg.head_dim, hidden_shape[1])
        for weight, heads in zip(weights, (query_heads, cfg.num_kv_heads, cfg.num_kv_heads), strict=True)
    ):
        return None
    dead = (*q_chain, *k_chain, *v_chain, key_update, value_update)
    dead_ids = {item.id for item in dead}
    if (
        len(dead_ids) != len(dead) or uses[state.id] != 1
        or any(uses[item.id] != 1 or item.id in protected for item in dead if item.id != value_update.id)
    ):
        return None
    inputs = (hidden, *weights, table, state, layer)
    fused_id = f"{node.id}_qkv_cache"
    if len({item.id for item in inputs}) != len(inputs) or fused_id in node_map:
        return None
    advances = {key_update.inputs[3], value_update.inputs[3]}
    body = []
    after_key_update = False
    for item in node_map.values():
        if item.id == node.id:
            break
        if item.id in dead_ids or item.id in advances:
            body.append(replace(item, metadata={}))
        elif after_key_update and not item.effect.is_pure:
            return None
        after_key_update |= item.id == key_update.id
    fused = _build_region_node(
        fused_id, inputs, tuple(body), (query.id, value_update.id),
        pattern="attention_epilogue",
        schedule_hint={
            "fusion_kind": "singleton_qkv_cache",
            "hidden_size": hidden_shape[1],
            "query_heads": query_heads,
            "num_kv_heads": cfg.num_kv_heads,
            "head_dim": cfg.head_dim,
        },
        metadata=node.metadata,
    )
    get_query = Node(query.id, "builtin.get_item", (fused.id,), query.type, attrs={"index": 0})
    get_state = Node(value_update.id, "builtin.get_item", (fused.id,), value_update.type, attrs={"index": 1})
    kernels = (q_proj, k_proj, v_proj, *(item for item in body if item.op == "nn.rope"), key_update, value_update)
    return (
        (fused, get_query, get_state, node), tuple(item.id for item in dead), kernels,
        "attention_epilogue", "singleton_qkv_cache",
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
