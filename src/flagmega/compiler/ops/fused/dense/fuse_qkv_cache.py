# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Form the BF16 singleton QKV projection, RoPE and cache update region."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from dataclasses import replace
from math import prod

from flagmega.compiler.core.rewrite.engine.fusion_registry import register_fusion_matcher
from flagmega.compiler.ops.fused.fuse_structured_regions import _build_region_node
from flagmega.contracts.hardware_model import PolicyThresholds
from flagmega.ir import DType, Node, RefType, TensorType, VectorType, logical_type
from flagmega.ir.core.model import DistributedType
from flagmega.ir.fusion.op_fusion import has_ops
from flagmega.ir.schemas.states.paged_attention import paged_attention_state_config_from_type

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


def _input_norm(
    hidden: Node, width: int, nodes: Mapping[str, Node], uses: Counter[str], protected: set[str],
    captured_ids: set[str],
) -> tuple[Node, Node, Node, tuple[Node, ...]] | None:
    if width > PolicyThresholds().norm_single_pass_max_elements:
        return None

    chain = []
    expected_uses = 3
    norm = hidden
    while norm.op == "distributed.sharded_view":
        if uses[norm.id] != expected_uses or norm.id in protected or _shape(norm, DType.BFLOAT16) != (1, width):
            return None
        chain.append(norm)
        norm = nodes[norm.inputs[0]]
        expected_uses = 1

    if (
        norm.op != "nn.rms_norm" or uses[norm.id] != expected_uses or norm.id in protected or has_ops(norm.attrs)
        or norm.attrs.get("compute_profile", "default") != "default"
        or _shape(norm, DType.BFLOAT16) != (1, width)
    ):
        return None
    value, scale = (nodes[name] for name in norm.inputs)
    if (
        value.id == scale.id or {value.id, scale.id} & captured_ids
        or _shape(value, DType.BFLOAT16) != (1, width) or _shape(scale, DType.BFLOAT16) != (width,)
    ):
        return None
    return value, scale, norm, tuple(chain)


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
    projection_inputs = (*weights, table, state, layer)
    inputs = (hidden, *projection_inputs)
    norm_attrs = {}
    norm = _input_norm(
        hidden, hidden_shape[1], node_map, uses, protected, {item.id for item in projection_inputs},
    )
    if norm is not None:
        value, scale, rms_norm, norm_views = norm
        inputs = (value, *projection_inputs, scale)
        dead = (rms_norm, *norm_views, *dead)
        dead_ids.update(item.id for item in (rms_norm, *norm_views))
        norm_attrs = {
            "norm_epsilon": rms_norm.attrs["epsilon"],
            "norm_weight_bias": rms_norm.attrs["weight_bias"],
        }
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
            **norm_attrs,
        },
        metadata=node.metadata,
    )
    get_query = Node(query.id, "builtin.get_item", (fused.id,), query.type, attrs={"index": 0})
    get_state = Node(value_update.id, "builtin.get_item", (fused.id,), value_update.type, attrs={"index": 1})
    kernels = (
        q_proj, k_proj, v_proj, *(item for item in body if item.op in ("nn.rms_norm", "nn.rope")),
        key_update, value_update,
    )
    return (
        (fused, get_query, get_state, node), tuple(item.id for item in dead), kernels,
        "attention_epilogue", "singleton_qkv_cache",
    )
