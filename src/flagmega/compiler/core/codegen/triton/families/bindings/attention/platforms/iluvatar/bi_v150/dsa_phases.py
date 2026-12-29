# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Triton dsa corex phases."""

from __future__ import annotations

from math import isfinite, prod

from flagmega.compiler.core.codegen.triton.families.bindings.common import (
    _buffer,
    _checked_native_views,
    _parameter,
    _pointer,
    _scalar_expression,
    _static_shape,
    _tensor_type,
)
from flagmega.compiler.core.codegen.triton.layout.single_owner import corex_dsa_decode_recipe
from flagmega.errors import CodegenError, IRSchemaError
from flagmega.ir import DType, RefType, type_from_data
from flagmega.ir.schemas.states.paged_attention import is_ragged_paged_type, paged_attention_state_config_from_type


def _corex_decode_phased_call(raw, query, topk, state, layer_id, result, attrs, schedule):
    if (
        raw.get("platform") != "iluvatar"
        or raw["variant"] != "bi_v150_decode_phased"
        or schedule != "corex_decode_phased"
        or any(item.get("formal") == "gate" for item in raw.get("inputs", ()))
    ):
        raise CodegenError("CoreX phased DSA decode requires the iluvatar bi_v150_decode_phased variant.")
    query_type = _tensor_type(query["abi"])
    topk_type = _tensor_type(topk["abi"])
    result_type = _tensor_type(result["abi"])
    recipe = corex_dsa_decode_recipe(query_type, topk_type, result_type, attrs)
    scale = float(attrs["scale"])
    if recipe is None or not isfinite(scale) or scale <= 0:
        raise CodegenError("CoreX phased DSA decode requires the single-owner BF16 normalized slots contract.")
    state_param = _parameter(raw, "inputs", "state")
    if "type" in state_param:
        try:
            state_type = type_from_data(state_param["type"])
        except (IRSchemaError, KeyError, TypeError, ValueError) as error:
            raise CodegenError("CoreX phased DSA decode has an invalid paged-attention state type.") from error
        if not isinstance(state_type, RefType) or is_ragged_paged_type(state_type):
            raise CodegenError("CoreX phased DSA decode requires a non-ragged paged-attention state.")
        try:
            state_config = paged_attention_state_config_from_type(state_type)
        except IRSchemaError as error:
            raise CodegenError(str(error)) from error
        if (
            (
                state_config.cache_dtype,
                state_config.block_size,
                state_config.num_kv_heads,
                state_config.head_dim,
                state_config.lanes,
            )
            != (DType.BFLOAT16, 256, 2, 256, 8)
            or state_config.pooled_ratio is not None
            or state_config.kv_quant is not None
        ):
            raise CodegenError("CoreX phased DSA decode requires an unpooled BF16 256-slot KV cache.")
    cache = state[0]["abi"]
    cache_shape = _static_shape(cache, "logical_shape")
    cache_strides = tuple(int(value) for value in cache["scalar_storage_strides"])
    if (
        len(cache_shape) != 6
        or len(cache_strides) != 6
        or any(stride <= 0 for stride in cache_strides)
        or cache_shape[0] <= 0
        or cache_shape[1] <= 0
        or cache_shape[2:] != (2, 256, 2, 32)
        or cache["scalar_dtype"] != "bfloat16"
        or tuple(cache.get("scalar_lane_shape", ())) != (8,)
        or int(cache.get("scalar_lane_count", 1)) != 8
        or cache_strides[-1] != 8
        or state[3]["abi"]["scalar_dtype"] != "int64"
        or _static_shape(state[3]["abi"], "logical_shape") != (1,)
        or state[4]["abi"]["scalar_dtype"] != "int32"
        or _static_shape(state[4]["abi"], "logical_shape") != (1, cache_shape[0])
        or int(state[4]["abi"]["scalar_storage_strides"][-1]) != 1
        or tuple(query["abi"]["scalar_storage_strides"])[-2:] != (256, 8)
        or tuple(result["abi"]["scalar_storage_strides"])[-2:] != (256, 8)
        or int(topk["abi"]["scalar_storage_strides"][-1]) != 1
        or any(
            _static_shape(value["abi"], "local_capacity_shape") != _static_shape(value["abi"], "logical_shape")
            or value["abi"].get("owner_count", 1) != 1
            or value["abi"].get("placement_owner_count", 1) != 1
            or int(value["abi"].get("pool_scope_stride_bytes", 0))
            or int(value["abi"].get("component_stride_scalar_elements", 0))
            for value in (query, topk, result, *state)
        )
    ):
        raise CodegenError("CoreX phased DSA decode requires contiguous single-owner BF16 decode buffers.")
    params = raw.get("parameters", {})
    token_tile = params.get("token_tile")
    d_chunk = params.get("d_chunk")
    compute_num_warps = params.get("compute_num_warps")
    num_query_heads = 16
    num_kv_heads = 2
    heads_per_kv = num_query_heads // num_kv_heads
    head_dim = 256
    topk_width = 2051
    if (
        "q_group_size" in params
        or type(token_tile) is not int
        or token_tile != 64
        or type(d_chunk) is not int
        or d_chunk <= 0
        or d_chunk & (d_chunk - 1)
        or head_dim % d_chunk
        or type(compute_num_warps) is not int
        or compute_num_warps != 4
    ):
        raise CodegenError("CoreX phased DSA decode has invalid tiling or warp parameters.")
    num_tiles = (topk_width + token_tile - 1) // token_tile
    d_chunks = head_dim // d_chunk
    workspace_bindings = {
        "scores_ws": (_buffer(raw, "workspaces", "scores"), (DType.FLOAT32, (num_query_heads, topk_width))),
        "slot_base_ws": (_buffer(raw, "workspaces", "slot_base"), (DType.INT64, (topk_width,))),
        "softmax_stats_ws": (_buffer(raw, "workspaces", "softmax_stats"), (DType.FLOAT32, (num_query_heads, 2))),
        "tile_acc_ws": (
            _buffer(raw, "workspaces", "tile_acc"),
            (DType.FLOAT32, (num_query_heads, num_tiles, head_dim)),
        ),
    }
    if len(raw.get("workspaces", ())) != len(workspace_bindings):
        raise CodegenError("CoreX phased DSA decode requires the exact phased workspace set.")
    ws_pointers = _checked_native_views(
        raw,
        workspace_bindings,
        writable=tuple(workspace_bindings),
        label="CoreX phased DSA decode",
        alignment=1,
        state_aliases=False,
    )
    live_operands = (
        ("query", query, num_query_heads * head_dim * int(query["abi"]["scalar_itemsize"])),
        ("topk", topk, topk_width * int(topk["abi"]["scalar_itemsize"])),
        ("result", result, num_query_heads * head_dim * int(result["abi"]["scalar_itemsize"])),
    )
    for ws_name, (ws_binding, (ws_dtype, ws_shape)) in workspace_bindings.items():
        ws_start = int(ws_binding["abi"]["pool_byte_offset"])
        ws_end = ws_start + prod(ws_shape) * ws_dtype.itemsize
        for operand_name, operand_binding, operand_nbytes in live_operands:
            if ws_binding["runtime_argument"] != operand_binding["runtime_argument"]:
                continue
            operand_start = int(operand_binding["abi"]["pool_byte_offset"])
            operand_end = operand_start + operand_nbytes
            if ws_start < operand_end and operand_start < ws_end:
                raise CodegenError(
                    f"CoreX phased DSA decode workspace {ws_name!r} overlaps {operand_name}."
                )
    # Phase 1 runs one CTA per query head so score and rolling softmax stats
    # keep the [64, 256] sliced reduction layout; PV launches independent
    # (head, tile, d_block) CTAs so each [64, d_chunk] FP32 value tile stays
    # within the BI-V150 register budget.
    score_grid = num_query_heads
    pv_grid = num_query_heads * num_tiles * d_chunks
    return {
        "query": _pointer(query),
        "topk": _pointer(topk),
        "kv_cache": _pointer(state[0]),
        "query_start_loc": _pointer(state[1]),
        "sequence_lengths": _pointer(state[2]),
        "slot_mapping": _pointer(state[3]),
        "block_table": _pointer(state[4]),
        "layer_id": _scalar_expression(layer_id),
        "result": _pointer(result),
        **ws_pointers,
        "num_query_heads": num_query_heads,
        "num_kv_heads": num_kv_heads,
        "heads_per_kv": heads_per_kv,
        "head_dim": head_dim,
        "block_size": 256,
        "num_layers": cache_shape[1],
        "topk_width": topk_width,
        "token_tile": token_tile,
        "num_tiles": num_tiles,
        "d_chunk": d_chunk,
        "d_chunks": d_chunks,
        "query_head_stride": int(query["abi"]["scalar_storage_strides"][-2]),
        "query_dim_stride": int(query["abi"]["scalar_storage_strides"][-1]),
        "topk_stride": int(topk["abi"]["scalar_storage_strides"][-1]),
        "result_head_stride": int(result["abi"]["scalar_storage_strides"][-2]),
        "result_dim_stride": int(result["abi"]["scalar_storage_strides"][-1]),
        "cache_strides": cache_strides,
        "scale": repr(scale),
        "decode_schedule": schedule,
        "probability_rounding": "normalized",
        "index_traversal": "slots",
        "corex_dsa_phased": True,
        "corex_dsa_phases": (
            ("score", score_grid, compute_num_warps),
            ("pv", pv_grid, compute_num_warps),
            ("reduce", num_query_heads * d_chunks, compute_num_warps),
        ),
    }


def expand_corex_dsa_phases(program, launch):
    calls = program["render_calls"]
    if not any(call.get("corex_dsa_phased") for call in calls):
        yield program, launch
        return
    if (
        len(calls) != 1
        or len(program["entry_events"]) != 1
        or program["device_functions"]
        or program["pipeline_schedule"] is not None
        or launch["requires_grid_wide_sync"]
        or launch["grid"] != [1, 1, 1]
        or launch.get("program_kind") != "ordinary"
        or "launch_recipe" in launch
        or launch.get("task_owner_partition") is not None
        or program.get("tasks_per_owner", 1) != 1
    ):
        raise CodegenError("CoreX phased DSA decode requires one isolated ordinary single-owner launch.")
    (event,) = program["entry_events"]
    if event["kind"] != "tir.kernel_call" or event.get("barrier_before"):
        raise CodegenError("CoreX phased DSA decode requires one direct barrier-free kernel call.")
    (call,) = calls
    if (
        call.get("family") != "dsa_paged_attention"
        or call.get("variant") != "bi_v150_decode_phased"
        or call.get("decode_schedule") != "corex_decode_phased"
    ):
        raise CodegenError("CoreX phased DSA decode requires the iluvatar bi_v150_decode_phased variant.")
    parent = program["symbol"]
    phases = call["corex_dsa_phases"]
    expected_phases = (
        ("score", call["num_query_heads"], 4),
        ("pv", call["num_query_heads"] * call["num_tiles"] * call["d_chunks"], 4),
        ("reduce", call["num_query_heads"] * call["d_chunks"], 4),
    )
    if tuple(tuple(item) for item in phases) != expected_phases:
        raise CodegenError("CoreX phased DSA decode has invalid phase launch geometry.")
    for index, (phase, tasks, warps) in enumerate(phases):
        symbol = parent if index == len(phases) - 1 else f"{parent}_{phase}"
        geometry = {"symbol": symbol, "grid": [tasks, 1, 1], "num_warps": warps}
        yield (
            {
                **program,
                **geometry,
                "phased_parent": parent,
                "render_calls": [{**call, "corex_dsa_phase": phase}],
            },
            {**launch, **geometry},
        )
