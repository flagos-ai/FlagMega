# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Bind the Hopper singleton QKV/cache region to its scalar storage ABI."""

from collections.abc import Mapping

from flagmega.compiler.core.codegen.triton.families.bindings.common import (
    _next_power_of_two,
    _pointer,
    _scalar_expression,
    _static_shape,
    register_builtin_family_encoder,
)
from flagmega.compiler.core.codegen.triton.families.selection.core import propose_ragged
from flagmega.compiler.core.codegen.triton.layout.physical_access import emit_local_scalar_offset
from flagmega.compiler.ops.fused.codegen.triton.select import register_fused_region_provider
from flagmega.ir import Node, logical_type

_FAMILY = "qkv_cache_projection"


@register_fused_region_provider("singleton_qkv_cache")
def propose_singleton_qkv_cache(node: Node, context, hint: Mapping[str, object]):
    impls = context.implementations(_FAMILY, node=node)
    if not impls:
        return None
    head_dim = int(hint["head_dim"])
    work = (int(hint["query_heads"]) + 2 * int(hint["num_kv_heads"])) * (head_dim // 2)
    hidden_size = logical_type(context.module.node_map[node.inputs[0]].type).shape[-1].fixed_value
    preferred_tile = 2 if work >= 1024 and hidden_size == 2048 and head_dim == 64 else 4
    selected = next(
        (impl for impl in impls if impl.parameters["tile_pairs"] == preferred_tile),
        impls[0],
    )
    return propose_ragged(
        node, context, _FAMILY, work, tile=selected.parameters["tile_pairs"], implementations=(selected,),
    )


def _vector_offset(binding, coordinates, column):
    abi = binding["abi"]
    lanes = int(abi["scalar_lane_count"])
    return emit_local_scalar_offset(
        abi, (*coordinates, f"({column}) // {lanes}"), lane_coordinate=f"({column}) % {lanes}",
    )


@register_builtin_family_encoder(_FAMILY)
def singleton_qkv_cache_call(raw):
    x, q, k, v, rope, state, layer, *norm_scale = (entry["buffers"] for entry in raw["inputs"])
    cache, _, _, slots, _ = state
    query = raw["outputs"][0]["buffers"][0]
    attrs = raw["semantic_attrs"]
    params = raw["parameters"]
    pages, _, _, block_size, _, _ = _static_shape(cache["abi"], "local_capacity_shape")
    cache_coordinates = ("page", "layer", "plane", "offset", "head")
    norm_args = {}
    if norm_scale:
        (scale,) = norm_scale[0]
        norm_args = {
            "norm_scale": _pointer(scale),
            "norm_hidden_offset": emit_local_scalar_offset(x[0]["abi"], ("0", "norm_lane")),
            "norm_full_scale_offset": emit_local_scalar_offset(scale["abi"], ("norm_lane",)),
            "norm_tile": _next_power_of_two(int(attrs["hidden_size"])),
            "norm_epsilon": repr(float(attrs["norm_epsilon"])),
            "norm_weight_bias": repr(float(attrs["norm_weight_bias"])),
        }
    width = int(attrs["hidden_size"])
    weights = ((q[0], int(attrs["query_heads"])), (k[0], int(attrs["num_kv_heads"])),
               (v[0], int(attrs["num_kv_heads"])))
    if (
        norm_args and params.get("pdl_weight_preload") in (2, 3, 4) and width == 2048
        and params["tile_pairs"] in (2, 4) and params["block_k"] in (256, 512)
        and params["num_warps"] == params["tile_pairs"]
        and all(weight["actual"] in raw.get("readonly_inputs", ()) for weight, _ in weights)
    ):
        head_dim = int(attrs["head_dim"])
        if all(
            tuple(weight["abi"]["local_capacity_shape"]) == (head_dim * heads, width)
            and tuple(weight["abi"]["scalar_storage_strides"]) == (width, 1)
            and weight["abi"].get("scalar_dtype") == "bfloat16"
            and weight["abi"].get("owner_count") == 1
            and weight["abi"].get("coordinate_space") == "canonical_global"
            and tuple(weight["abi"].get("logical_coordinate_expressions", ())) == ("local_coord_0", "local_coord_1")
            and int(weight["abi"].get("alignment_bytes", 1)) >= 16
            for weight, heads in weights
        ):
            norm_args.update(
                handles_pdl=True,
                pipelined_qkv_weights=int(params["pdl_weight_preload"]),
                norm_scale_preload=norm_scale[0][0]["actual"] in raw.get("readonly_inputs", ()),
            )
    return {
        **norm_args,
        "hidden": _pointer(x[0]),
        "hidden_offset": emit_local_scalar_offset(x[0]["abi"], ("0", "kk")),
        "q_weight": _pointer(q[0]),
        "q_strides": tuple(q[0]["abi"]["scalar_storage_strides"]),
        "k_weight": _pointer(k[0]),
        "k_strides": tuple(k[0]["abi"]["scalar_storage_strides"]),
        "v_weight": _pointer(v[0]),
        "v_strides": tuple(v[0]["abi"]["scalar_storage_strides"]),
        "rope": _pointer(rope[0]),
        "rope_cos": emit_local_scalar_offset(rope[0]["abi"], ("0", "0", "d")),
        "rope_sin": emit_local_scalar_offset(rope[0]["abi"], ("0", "1", "d")),
        "cache": _pointer(cache),
        "cache_offset0": _vector_offset(cache, cache_coordinates, "d"),
        "cache_offset1": _vector_offset(cache, cache_coordinates, "d + HALF"),
        "slots": _pointer(slots),
        "layer": _scalar_expression(layer[0]),
        "query": _pointer(query),
        "query_offset0": _vector_offset(query, ("0", "head"), "d"),
        "query_offset1": _vector_offset(query, ("0", "head"), "d + HALF"),
        "hidden_size": int(attrs["hidden_size"]),
        "head_dim": int(attrs["head_dim"]),
        "query_heads": int(attrs["query_heads"]),
        "kv_heads": int(attrs["num_kv_heads"]),
        "blocks": pages,
        "block_size": block_size,
        "tile_pairs": int(params["tile_pairs"]),
        "block_k": int(params["block_k"]),
    }
