# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Bind one-owner ragged kernels to bufferized scalar storage."""

from math import e, log2

from flagmega.compiler.core.codegen.triton.families.bindings.common import (
    _buffer,
    _next_power_of_two,
    _pointer,
    _scalar_expression,
    _static_shape,
    _triton_dtype,
    register_builtin_family_encoder,
)
from flagmega.compiler.core.codegen.triton.layout.physical_access import emit_active_extent, emit_local_scalar_offset
from flagmega.ir import type_from_data
from flagmega.ir.schemas.states.paged_attention import is_ragged_paged_type


def _input(raw, name, index=0):
    return _buffer(raw, "inputs", name, index)


def _output(raw, name="result"):
    return _buffer(raw, "outputs", name)


def _shape(buffer):
    return _static_shape(buffer["abi"], "local_capacity_shape")


def _dtype(buffer):
    return _triton_dtype(buffer["abi"]["scalar_dtype"])


def _axis(buffer, axis=0):
    return emit_active_extent(buffer["abi"], axis)


def _attention_offset(raw, buffer, token, head, dim):
    axes = {"seq": token, "head": head, "dim": dim}
    lanes = int(buffer["abi"].get("scalar_lane_count", 1))
    if lanes > 1:
        axes["dim"] = f"(({dim}) // {lanes})"
    coordinates = tuple(axes[axis] for axis in raw["semantic_attrs"]["layout"])
    lane = None if lanes == 1 else f"(({dim}) % {lanes})"
    return emit_local_scalar_offset(buffer["abi"], coordinates, lane_coordinate=lane)


@register_builtin_family_encoder('rotary_positions')
def rotary_positions_call(raw):
    positions = _input(raw, "state")
    attrs = raw["semantic_attrs"]
    width = attrs["head_dim"]
    cache = raw["inputs"][2].get("buffers", ()) if len(raw["inputs"]) > 2 else ()
    table = _input(raw, "cache") if cache else None
    return {
        **({"cooperative_guard": "(tl.program_id(0) == 0) & (tl.program_id(1) == 0) & (tl.program_id(2) == 0)"}
           if raw.get("parameters", {}).get("cooperative_single_token") else {}),
        "positions": _pointer(positions),
        "cos": _pointer(_output(raw, "result_0")),
        "sin": _pointer(_output(raw, "result_1")),
        "rows": _axis(positions),
        "width": width, "tile": _next_power_of_two(width),
        "theta": repr(attrs["theta"]),
        "log2_theta": repr(log2(float(attrs["theta"]))),
        "scale": repr(attrs["attention_scaling"]),
        "accurate": attrs.get("math_mode") == "accurate",
        "frequencies": tuple(repr(value) for value in attrs.get("inverse_frequencies", ())),
        "frequencies_tuple": tuple(float(value) for value in attrs.get("inverse_frequencies", ())),
        "table": _pointer(table) if table else None,
        "has_table": bool(table),
        "positions_in_table": _shape(table)[0] if table else 0,
    }


def _paged_bindings(raw):
    cache, offsets, lengths, slots, pages = (_input(raw, "state", index) for index in range(5))
    blocks, layers, _, block, heads, packed_width = _shape(cache)
    width = packed_width * int(cache["abi"]["scalar_lane_count"])
    return {
        "cache": _pointer(cache), "offsets": _pointer(offsets), "lengths": _pointer(lengths),
        "slots": _pointer(slots), "pages": _pointer(pages),
        "blocks": blocks, "layers": layers, "block": block, "heads": heads, "width": width,
        "page_width": _shape(pages)[1], "sequences": _axis(lengths),
        "layer": _scalar_expression(_input(raw, "layer_id")),
    }


@register_builtin_family_encoder('ragged_kv_update')
def ragged_kv_update_call(raw):
    result = _paged_bindings(raw)
    slots = _input(raw, "slots")
    attrs = raw["semantic_attrs"]
    width, heads = result["width"], result["heads"]
    pair = raw["semantic_op"] == "nn.update_paged_attention_kv_cache_pair"
    return {
        **result, "chunk": _pointer(slots), "tile": min(256, _next_power_of_two(width * heads)),
        "cooperative_single_token": raw.get("parameters", {}).get("cooperative_single_token", False),
        "tokens": _axis(slots),
        "key": pair or attrs["cache_kind"] == "key", "value": pair or attrs["cache_kind"] == "value",
        "key_offset": _attention_offset(raw, slots, "token", "head", "dim"),
        "value_offset": _attention_offset(
            raw, slots, "token", "head", "dim" if not pair or attrs.get("shared_kv") else f"(dim + {width})"),
    }


@register_builtin_family_encoder('ragged_paged_attention')
def ragged_paged_attention_call(raw):
    result = _paged_bindings(raw)
    query = _input(raw, "q")
    output = _output(raw)
    attrs = raw["semantic_attrs"]
    heads = _shape(query)[attrs["layout"].index("head")]
    tokens = _axis(query, attrs["layout"].index("seq"))
    has_indices = any(field["formal"] == "indices" and field["buffers"] for field in raw["inputs"])
    indices = _input(raw, "indices") if has_indices else None
    indexed_layout = raw.get("variant") in ("indexed", "indexed_mma")
    online = (indices is None or indexed_layout) and attrs.get("probability_rounding") == "online_bf16"
    params = raw.get("parameters", {})
    block_size = attrs["softmax_block_size"] if online else int(params.get("tile_kv", 32))
    if _input(raw, "state")["abi"]["scalar_dtype"] == "uint8":
        result["storage_rows"] = result["block"]
        result["block"] = result["storage_rows"] * 32 // 33
    else:
        result["storage_rows"] = result["block"]
    tile_m = params.get("flash_tile_m", params.get("tile_m", 64))
    tile_n = params.get("flash_tile_n", params.get("tile_n", 64))
    gqa_decode_extra = {}
    if raw.get("variant") == "sm120_gqa_decode":
        seq_ax, head_ax, dim_ax = (attrs["layout"].index(ax) for ax in ("seq", "head", "dim"))
        q_strides = tuple(int(v) for v in query["abi"]["scalar_storage_strides"])
        q_lanes = int(query["abi"].get("scalar_lane_count", 1))
        o_strides = tuple(int(v) for v in output["abi"]["scalar_storage_strides"])
        o_lanes = int(output["abi"].get("scalar_lane_count", 1))
        max_tokens = int(params.get("max_tokens", _shape(query)[seq_ax]))
        num_splits = int(params.get("num_splits", 16))
        num_warps = int(params.get("num_warps", 4))
        g_group = heads // result["heads"]
        gqa_decode_extra = {
            "gqa_partial_m": _pointer(_buffer(raw, "workspaces", "gqa_partial_m")),
            "gqa_partial_l": _pointer(_buffer(raw, "workspaces", "gqa_partial_l")),
            "gqa_partial_acc": _pointer(_buffer(raw, "workspaces", "gqa_partial_acc")),
            "q_stride_t": q_strides[seq_ax],
            "q_stride_h": q_strides[head_ax],
            "q_stride_d": q_strides[dim_ax] // q_lanes,
            "out_stride_t": o_strides[seq_ax],
            "out_stride_h": o_strides[head_ax],
            "out_stride_d": o_strides[dim_ax] // o_lanes,
            "out_dtype": _dtype(output),
            "g_pad": max(16, _next_power_of_two(g_group)),
            "num_splits": num_splits,
            "num_stages": int(params.get("num_stages", 1)),
            "native_phases": (
                ("split_k", (max_tokens, result["heads"], num_splits), num_warps, None),
                ("reduce", (max_tokens, heads, 1), 4, None),
            ),
        }
    if raw.get("variant") == "indexed_split_kv":
        num_splits = int(params["num_splits"])
        merge_tile = int(params["merge_tile"])
        gqa_decode_extra = {
            "gqa_partial_m": _pointer(_buffer(raw, "workspaces", "gqa_partial_m")),
            "gqa_partial_l": _pointer(_buffer(raw, "workspaces", "gqa_partial_l")),
            "gqa_partial_acc": _pointer(_buffer(raw, "workspaces", "gqa_partial_acc")),
            "num_splits": num_splits,
            "merge_tile": merge_tile,
            "native_phases": (
                ("split_kv", (heads, num_splits, 1), 4, None),
                ("merge_kv", (heads, -(-result["width"] // merge_tile), 1), 4, None),
            ),
        }
    gqa_group = heads // result["heads"] if result["heads"] > 0 else 1
    gqa_q_tok = tile_m // gqa_group if (not gqa_decode_extra and gqa_group >= 4 and tile_m % gqa_group == 0) else 0
    flash_head_expr = "q_heads[:, None]" if gqa_q_tok else "head"
    key_dtype = _dtype(_input(raw, "state"))
    prefix_tile = params.get("normalized_prefix_tile", 0)
    cooperative = params.get("cooperative_single_token", False)
    ordinary_short_prefix = tokens in (1, "1") and result["width"] == 64
    short_prefix_tile = (
        prefix_tile if prefix_tile == 128 and block_size == 32
        and (cooperative or ordinary_short_prefix) and not online and indices is None
        and _dtype(query) == key_dtype == "tl.bfloat16" and result["width"] in (64, 128)
        else 0
    )
    return {
        **result,
        "cooperative_single_token": cooperative,
        "quantized_cache": _input(raw, "state")["abi"]["scalar_dtype"] == "uint8",
        "query": _pointer(query), "output": _pointer(output), "query_heads": heads,
        "gqa_group": gqa_group, "gqa_q_tok": gqa_q_tok,
        "tile_d": _next_power_of_two(result["width"]), "tile_kv": _next_power_of_two(block_size),
        "tile_m": tile_m, "tile_n": tile_n,
        "num_stages": params.get("flash_num_stages", 2),
        "short_prefix_tile": short_prefix_tile,
        "online": online, "softmax_block": block_size, "reverse": attrs.get("softmax_traversal") == "reverse",
        "is_ragged_state": is_ragged_paged_type(type_from_data(
            next(item["type"] for item in raw["inputs"] if item["formal"] == "state"))),
        "tokens": tokens,
        "scale": repr(attrs["scale"]), "query_dtype": _dtype(query),
        "indices": _pointer(indices) if indices else None,
        "index_width": _axis(indices, 1) if indices else None,
        "index_scan_tile": params.get("index_scan_tile", 0),
        "index_scan_offset": emit_local_scalar_offset(indices["abi"], ("token", "scan_position")) if indices else None,
        "index_row_stride": indices["abi"]["scalar_storage_strides"][0] if indices else 0,
        "index_offset": emit_local_scalar_offset(indices["abi"], ("token", "begin + row")) if indices else None,
        "query_offset": _attention_offset(raw, query, "token", "head", "dim"),
        "output_offset": _attention_offset(raw, output, "token", "head", "dim"),
        **({
            "mma_query_offset": _attention_offset(raw, query, "0", "head[:, None]", "reduction[None, :]"),
            "mma_output_offset": _attention_offset(raw, output, "0", "head[:, None]", "dim[None, :]"),
            "scale_log2": repr(float(attrs["scale"]) * log2(e)),
        } if raw.get("variant") == "indexed_mma" else {}),
        "flash_query_offset": _attention_offset(raw, query, "q_rows[:, None]", flash_head_expr, "dim[None, :]"),
        "flash_output_offset": _attention_offset(raw, output, "q_rows[:, None]", flash_head_expr, "dim[None, :]"),
        **gqa_decode_extra,
    }


@register_builtin_family_encoder('sdpa')
def sdpa_call(raw):
    query = _input(raw, "query")
    key = _input(raw, "key")
    value = _input(raw, "value")
    has_prefix = (
        any(field["formal"] == "prefix_kv" and field["buffers"] for field in raw["inputs"])
        and any(field["formal"] == "prefix_kv_1" and field["buffers"] for field in raw["inputs"])
    )
    has_prefix_bounds = has_prefix and any(
        field["formal"] == "prefix_kv_2" and field["buffers"] for field in raw["inputs"]
    )
    prefix_key = _input(raw, "prefix_kv") if has_prefix else None
    prefix_value = _input(raw, "prefix_kv_1") if has_prefix else None
    prefix_bounds = _input(raw, "prefix_kv_2") if has_prefix_bounds else None
    prefix_cap = _shape(prefix_key)[0] if has_prefix else 0
    output = _output(raw)
    attrs = raw["semantic_attrs"]
    params = raw.get("parameters", {})
    q_cap, q_heads, head_dim = _shape(query)
    kv_cap, kv_heads, _ = _shape(key)
    scale = attrs.get("scale")
    scale_value = float(scale) if scale is not None else (head_dim ** -0.5)
    tile_m = params.get("flash_tile_m", params.get("tile_m", 32))
    tile_n = params.get("flash_tile_n", params.get("tile_n", 64))
    max_head_tile = int(params.get("max_head_tile", 256))
    chunked_tile = int(params.get("chunked_d_tile", 128))
    chunked_d = head_dim > max_head_tile
    num_warps = int(params.get("compute_num_warps", 4))
    causal = bool(attrs.get("causal", False))
    q_divisible = not query["abi"].get("active_shape_data") and q_cap % tile_m == 0
    kv_divisible = not key["abi"].get("active_shape_data") and kv_cap % tile_n == 0
    sdpa_dispatch = str(params.get("sdpa_dispatch", "generic"))
    use_fp8_d256_flash = sdpa_dispatch == "fp8_d256" and not chunked_d and not has_prefix and not causal
    use_async_flash = sdpa_dispatch == "async" and not chunked_d and not has_prefix_bounds
    use_split_flash = sdpa_dispatch == "split" and not chunked_d and not has_prefix
    double_buffer = False
    mma_warps_m = (
        num_warps
        if (use_async_flash or use_split_flash or use_fp8_d256_flash)
        else min(num_warps, max(1, tile_m // 16))
    )
    mma_warps_n = (
        1 if (use_async_flash or use_split_flash or use_fp8_d256_flash) else max(1, num_warps // mma_warps_m)
    )
    split_d_hi = max(16, _next_power_of_two(head_dim - 64)) if use_split_flash else 16
    return {
        "query": _pointer(query),
        "key": _pointer(key),
        "value": _pointer(value),
        "has_prefix": has_prefix,
        "has_prefix_bounds": has_prefix_bounds,
        "prefix_key": _pointer(prefix_key) if has_prefix else None,
        "prefix_value": _pointer(prefix_value) if has_prefix else None,
        "prefix_bounds": _pointer(prefix_bounds) if has_prefix_bounds else None,
        "prefix_cap": prefix_cap,
        "prefix_tokens": _axis(prefix_key, 0) if has_prefix else "0",
        "output": _pointer(output),
        "q_tokens": _axis(query, 0),
        "kv_tokens": _axis(key, 0),
        "q_divisible": q_divisible,
        "kv_divisible": kv_divisible,
        "use_async_flash": use_async_flash,
        "use_fp8_d256_flash": use_fp8_d256_flash,
        "use_split_flash": use_split_flash,
        "split_d_hi": split_d_hi,
        "double_buffer": double_buffer,
        "query_heads": q_heads,
        "kv_heads": kv_heads,
        "head_dim": head_dim,
        "chunked_d": chunked_d,
        "bd_out": chunked_tile if chunked_d else _next_power_of_two(head_dim),
        "tiles_d": -(-head_dim // chunked_tile) if chunked_d else 1,
        "tile_d": _next_power_of_two(head_dim),
        "tile_kv": int(params.get("tile_kv", 32)),
        "tile_m": tile_m,
        "tile_n": tile_n,
        "mma_warps_m": mma_warps_m,
        "mma_warps_n": mma_warps_n,
        "num_stages": params.get("flash_num_stages", 2),
        "scale": repr(scale_value),
        "causal": causal,
        "dtype": _dtype(query),
    }


@register_builtin_family_encoder('rope')
def rope_call(raw):
    value = _input(raw, "value")
    table = _input(raw, "table")
    result = _output(raw)
    attrs = raw["semantic_attrs"]
    _, heads, head_dim = _shape(value)
    half = _shape(table)[2]
    rotary_dim = half * 2
    tail_dim = head_dim - rotary_dim
    out_dtype = _dtype(value)
    table_dtype = _dtype(table)
    work_dtype = out_dtype if attrs.get("round_products", False) else table_dtype
    row_stride = value["abi"]["scalar_storage_strides"][0]
    head_stride = value["abi"]["scalar_storage_strides"][1]
    out_row_stride = result["abi"]["scalar_storage_strides"][0]
    interleaved = bool(attrs.get("interleaved", False))
    packed_bf16 = (
        interleaved
        and tail_dim == 0
        and out_dtype == "tl.bfloat16"
        and row_stride % 2 == 0
        and head_stride % 2 == 0
        and out_row_stride % 2 == 0
    )
    return {
        "value": _pointer(value),
        "table": _pointer(table),
        "result": _pointer(result),
        "rows": _axis(value, 0),
        "heads": heads,
        "half": half,
        "rotary_dim": rotary_dim,
        "tail_dim": tail_dim,
        "tile_tail": _next_power_of_two(tail_dim) if tail_dim > 0 else 0,
        "tile_h": _next_power_of_two(heads),
        "tile_half": _next_power_of_two(half),
        "row_stride": row_stride,
        "head_stride": head_stride,
        "out_row_stride": out_row_stride,
        "table_row_stride": table["abi"]["scalar_storage_strides"][0],
        "interleaved": interleaved,
        "packed_bf16_interleaved": packed_bf16,
        "work_dtype": work_dtype,
        "out_dtype": out_dtype,
    }


