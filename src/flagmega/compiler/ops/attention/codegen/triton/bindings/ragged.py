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
from flagmega.compiler.core.codegen.triton.layout.affine_index import simplify_affine_index
from flagmega.compiler.core.codegen.triton.layout.physical_access import emit_active_extent, emit_local_scalar_offset
from flagmega.compiler.ops.attention.codegen.triton.workspaces import uses_fp8_union_schedule
from flagmega.ir import type_from_data
from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe
from flagmega.ir.schemas.states.paged_attention import paged_attention_state_config_from_type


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
    lanes = int(buffer["abi"].get("scalar_lane_count", 1))
    axes = {"seq": token, "head": head, "dim": f"(({dim}) // {lanes})" if lanes > 1 else dim}
    coords = tuple(axes[axis] for axis in raw["semantic_attrs"]["layout"])
    lane = None if lanes == 1 else f"(({dim}) % {lanes})"
    offset = emit_local_scalar_offset(buffer["abi"], coords, lane_coordinate=lane)
    return simplify_affine_index(offset, _truncating=True) if lanes > 1 else offset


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
    state_type = next(item["type"] for item in raw["inputs"] if item["formal"] == "state")
    config = paged_attention_state_config_from_type(type_from_data(state_type))
    blocks, layers, _, storage_rows, heads, packed_width = _shape(cache)
    width = packed_width * int(cache["abi"]["scalar_lane_count"])
    return {
        "cache": _pointer(cache), "offsets": _pointer(offsets), "lengths": _pointer(lengths),
        "slots": _pointer(slots), "pages": _pointer(pages),
        "blocks": blocks, "layers": layers, "block": config.block_size, "heads": heads, "width": width,
        "kv_quant": config.kv_quant, "storage_rows": storage_rows, "is_ragged_state": config.is_ragged,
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
    gate = None
    if raw["semantic_attrs"].get("fusion_kind") == "paged_attention_gate":
        q, state, layer, gate_arg = raw["inputs"]
        gate = gate_arg["buffers"][0]
        raw = {**raw, "inputs": [
            {**q, "formal": "q"}, {**state, "formal": "state"}, {**layer, "formal": "layer_id"},
        ]}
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
    tile_m = params.get("flash_tile_m", params.get("tile_m", 64))
    tile_n = params.get("flash_tile_n", params.get("tile_n", 64))
    gqa_decode_extra = {}
    flash_quantized = raw.get("variant") in ("sm120_flash_int8_g64", "sm120_flash_paged_fp8", "sm120_flash_paged_nvfp4")
    fp8_decode = raw.get("variant") in ("sm120_gqa_decode_fp8", "sm120_gqa_decode_fp8_sparse")
    packed_union = fp8_decode and uses_fp8_union_schedule(params)
    packed_decode = fp8_decode or raw.get("variant") in ("sm120_gqa_decode_packed", "sm120_gqa_decode_nvfp4")
    gqa_decode = raw.get("variant") == "sm120_gqa_decode" or packed_decode
    if gqa_decode or flash_quantized:
        seq_ax, head_ax, dim_ax = (attrs["layout"].index(ax) for ax in ("seq", "head", "dim"))
        strides = {}
        operands = (("q", query), ("out", output))
        if gate is not None:
            operands += (("gate", gate),)
        for prefix, buf in operands:
            storage_strides = buf["abi"]["scalar_storage_strides"]
            lanes = int(buf["abi"].get("scalar_lane_count", 1))
            strides.update({
                f"{prefix}_stride_t": int(storage_strides[seq_ax]),
                f"{prefix}_stride_h": int(storage_strides[head_ax]),
                f"{prefix}_stride_d": int(storage_strides[dim_ax]) // lanes,
            })
    else:
        strides = {}
    if gqa_decode:
        max_tokens = int(params.get("max_tokens", _shape(query)[seq_ax]))
        num_splits = int(params.get("num_splits", 16))
        num_warps = int(params.get("num_warps", 4))
        phase_geometry = (
            ("split_k", (max_tokens, result["heads"], num_splits), num_warps, None),
            ("reduce", (max_tokens, heads, 1), 4, None),
        )
        if packed_decode:
            phase_geometry = tuple(
                (name, TaskLaunchRecipe.from_data(recipe).grid_upper_bound, warps, None,
                 {"phase_launch_recipe": recipe})
                for name, recipe, warps in params["native_phase_launch_recipes"]
            )
        gqa_decode_extra = {
            "gqa_partial_m": _pointer(_buffer(raw, "workspaces", "gqa_partial_m")),
            "gqa_partial_l": _pointer(_buffer(raw, "workspaces", "gqa_partial_l")),
            "gqa_partial_acc": _pointer(_buffer(raw, "workspaces", "gqa_partial_acc")),
            "out_dtype": _dtype(output),
            "g_pad": max(16, _next_power_of_two(heads // result["heads"])),
            "num_splits": num_splits,
            "split_pad": _next_power_of_two(num_splits),
            "num_stages": int(params.get("num_stages", 1)),
            "native_phases": phase_geometry,
        }
    if raw.get("variant") in ("indexed_split_kv", "c220_indexed_split_kv"):
        num_splits = int(params["num_splits"])
        merge_tile = int(params["merge_tile"])
        merge_tiles = -(-result["width"] // merge_tile)
        is_c220 = raw.get("variant") == "c220_indexed_split_kv"
        gqa_decode_extra = {
            "gqa_partial_m": _pointer(_buffer(raw, "workspaces", "gqa_partial_m")),
            "gqa_partial_l": _pointer(_buffer(raw, "workspaces", "gqa_partial_l")),
            "gqa_partial_acc": _pointer(_buffer(raw, "workspaces", "gqa_partial_acc")),
            "num_splits": num_splits,
            "split_pad": _next_power_of_two(num_splits),
            "merge_tile": merge_tile,
            "merge_tiles": merge_tiles,
            "native_phases": (
                ("split_kv", (heads * num_splits, 1, 1) if is_c220 else (heads, num_splits, 1), 4, None),
                ("merge_kv", (heads * merge_tiles, 1, 1) if is_c220 else (heads, merge_tiles, 1), 4, None),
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
    value_parts = int(params.get("normalized_value_parts", 1)) if not cooperative else 1
    pdl_decode_extra = {}
    if raw.get("variant") == "pdl_decode":
        pdl_decode_extra = {
            "handles_pdl": True,
            "pdl_block_n": int(params.get("block_n", 32)),
        }
    bound = {
        **result,
        **pdl_decode_extra,
        "value_parts": value_parts,
        "value_tile": _next_power_of_two(result["width"] // value_parts),
        "cooperative_single_token": cooperative,
        "quantized_cache": result["kv_quant"] is not None,
        "query": _pointer(query), "output": _pointer(output), "query_heads": heads,
        "gate": _pointer(gate) if gate is not None else None,
        "gqa_group": gqa_group, "gqa_q_tok": gqa_q_tok,
        "sparse_top_pages": params.get("sparse_top_pages", 0),
        "sparse_decode_top_pages": params.get("sparse_decode_top_pages", 0),
        "tile_d": _next_power_of_two(result["width"]), "tile_kv": _next_power_of_two(block_size),
        "tile_m": tile_m, "tile_n": tile_n,
        "num_stages": params.get("num_stages", 1) if gqa_decode else params.get("flash_num_stages", 2),
        "short_prefix_tile": short_prefix_tile,
        "online": online, "softmax_block": block_size, "reverse": attrs.get("softmax_traversal") == "reverse",
        "tokens": tokens,
        "scale": repr(attrs["scale"]), "query_dtype": _dtype(query),
        "indices": _pointer(indices) if indices else None,
        "index_width": _axis(indices, 1) if indices else None,
        "index_scan_tile": params.get("index_scan_tile", 0),
        "index_scan_offset": emit_local_scalar_offset(indices["abi"], ("token", "scan_position")) if indices else None,
        "index_row_stride": indices["abi"]["scalar_storage_strides"][0] if indices else 0,
        "index_offset": emit_local_scalar_offset(indices["abi"], ("token", "begin + row")) if indices else None,
        "query_offset": _attention_offset(raw, query, "token", "head", "dim"),
        "output_offset": _attention_offset(raw, output, "token", "head", "value_dim" if value_parts > 1 else "dim"),
        **({
            "mma_query_offset": _attention_offset(raw, query, "0", "head[:, None]", "reduction[None, :]"),
            "mma_output_offset": _attention_offset(raw, output, "0", "head[:, None]", "dim[None, :]"),
            "scale_log2": repr(float(attrs["scale"]) * log2(e)),
        } if raw.get("variant") == "indexed_mma" else {}),
        "flash_query_offset": _attention_offset(raw, query, "q_rows[:, None]", flash_head_expr, "dim[None, :]"),
        "flash_output_offset": _attention_offset(raw, output, "q_rows[:, None]", flash_head_expr, "dim[None, :]"),
        **strides, **gqa_decode_extra,
    }

    if result["kv_quant"] in ("fp8_e4m3", "nvfp4_g16") and (gqa_decode or flash_quantized):
        _bind_quantized_attention_arguments(bound, gqa_decode)
    if fp8_decode:
        phases = bound["phase_arguments"]
        phases["reduce"] += (f'slots={bound["slots"]}', f'offsets={bound["offsets"]}', f'lengths={bound["lengths"]}',
                             f'IS_RAGGED={bound["is_ragged_state"]}')
    if bound["sparse_decode_top_pages"]:
        selected = _pointer(_buffer(raw, "workspaces", "gqa_selected_pages"))
        union = {name: _pointer(_buffer(raw, "workspaces", f"gqa_{name}"))
                 for name in ("union_pages", "union_tok_mask", "union_ranks", "union_count")} if packed_union else {}
        _bind_sparse_decode_arguments(bound, selected, 64 if packed_union else int(params["sparse_tile_m"]),
                                      int(params["sparse_num_splits"]), union)
    if fp8_decode and params.get("tree_verify_enabled"):
        for name in phases:
            phases[name] += ("TREE_VERIFY_ENABLED=True",)
    return bound


def _bind_quantized_attention_arguments(call, decode):
    inputs = tuple(call[key] for key in ("query", "cache", "pages", "slots", "offsets", "lengths"))
    strides = tuple(call[f"q_stride_{axis}"] for axis in "thd")
    out_strides = tuple(call[f"out_stride_{axis}"] for axis in "thd")
    geometry = tuple(call[key] for key in ("heads", "gqa_group", "block", "storage_rows", "layers", "tile_m"))
    semantics = (f'{call["scale"]} * 1.4426950408889634', call["is_ragged_state"])
    gate = (call["gate"], *(call[f"gate_stride_{axis}"] for axis in "thd")) if call["gate"] else ()
    extents = (call["tokens"], call["layer"])
    if decode:
        partials = tuple(call[f"gqa_partial_{name}"] for name in ("m", "l", "acc"))
        call["phase_arguments"] = {
            "split_k": (
                *inputs, *partials, *extents, *strides, *geometry,
                call["tile_kv"], call["num_stages"], call["num_splits"], *semantics,
            ),
            "reduce": (
                *partials, call["output"], call["tokens"], *out_strides, call["query_heads"],
                call["num_splits"], *gate,
            ),
        }
    else:
        call["native_arguments"] = (
            *inputs, call["output"], *extents, *strides, *out_strides, *geometry,
            call["tile_n"], call["num_stages"], *semantics, *gate,
            f'SPARSE_TOP_PAGES={call["sparse_top_pages"]}', f'MAX_PAGES={call["page_width"]}',
        )


def _bind_sparse_decode_arguments(call, selected, tile_m, splits, union):
    phases = call["phase_arguments"]
    inputs = tuple(call[key] for key in ("query", "cache", "pages", "slots", "offsets", "lengths"))
    strides = tuple(call[f"q_stride_{axis}"] for axis in "thd")
    geometry = tuple(call[key] for key in ("heads", "gqa_group", "block", "storage_rows", "layers"))
    extents = (call["tokens"], call["layer"])
    partials = tuple(call[f"gqa_partial_{name}"] for name in ("m", "l", "acc"))
    top = call["sparse_decode_top_pages"]
    phases["select_pages"] = (
        *inputs, selected, *extents, *strides, *geometry, call["is_ragged_state"], top, call["page_width"],
    )
    phases["sparse_split_k"] = (
        *inputs, selected, *partials, *extents, *strides, *geometry, tile_m, call["tile_kv"], call["num_stages"],
        splits, f'{call["scale"]} * 1.4426950408889634', call["is_ragged_state"], top,
    )
    phases["split_k"] += (f"SPARSE_DECODE_TOP_PAGES={top}",)
    phases["reduce"] += (f"SPARSE_SPLITS={splits}",)
    if union:
        schedule = tuple(f"{name}={pointer}" for name, pointer in union.items())
        phases["split_k"] += (f"selected_pages={selected}", *schedule)
        phases["sparse_split_k"] += schedule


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
    prefix_split = {}
    if sdpa_dispatch == "prefix_split":
        splits = int(params["prefix_splits"])
        rows = q_cap * q_heads
        partials = tuple(_pointer(_buffer(raw, "workspaces", f"prefix_partial_{name}"))
                         for name in ("m", "l", "acc"))
        bounds = _pointer(prefix_bounds)
        split_recipe = {
            "schema": "flagmega.independent-linear-tiles/v1",
            "work_size": kv_heads * splits,
            "tile_size": 1,
            "ctas_per_sm": 1,
            "max_ctas": None,
            "program_kind": "ordinary",
        }
        reduce_recipe = {
            "schema": "flagmega.independent-linear-tiles/v1",
            "work_size": rows,
            "tile_size": 1,
            "ctas_per_sm": 1,
            "max_ctas": None,
            "program_kind": "ordinary",
        }
        prefix_split = {
            "use_prefix_split_flash": True,
            "native_phases": (
                ("split_k", (kv_heads * splits, 1, 1), 4, None, {"phase_launch_recipe": split_recipe}),
                ("reduce", (rows, 1, 1), 4, None, {"phase_launch_recipe": reduce_recipe}),
            ),
            "phase_arguments": {
                "split_k": (
                    *map(_pointer, (query, key, value, prefix_key, prefix_value)), bounds, *partials,
                    q_cap, kv_cap, q_heads, kv_heads, prefix_cap, splits, repr(scale_value),
                ),
                "reduce": (bounds, *partials, _pointer(output), rows, splits),
            },
        }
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
        **prefix_split,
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


