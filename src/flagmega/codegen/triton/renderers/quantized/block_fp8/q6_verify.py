# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Triton q6 verify."""

from __future__ import annotations

from flagmega.abi.programs.prefill_projection import (
    Q6_K_CAST_BLOCK,
    Q6_K_UNPACK_ROWS,
    prefill_projection_recipe,
    q6_k_affine_projection,
    q6_k_affine_row_bytes,
    q6_k_affine_value_bytes,
    q6_k_direct_unpack_recipe,
    q6_k_m8_tuning,
    q6_k_prefill_tile,
    q6_k_unpack_tasks,
)
from flagmega.codegen.triton.layout.physical_access import emit_active_extent
from flagmega.codegen.triton.renderers.common import (
    _buffer,
    _logical_dimensions,
    _pointer,
    _scalar_logical_axis_extent,
    _static_shape,
    verify_q8_planes,
    verify_split_outputs,
)
from flagmega.errors import CodegenError
from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe
from flagmega.ir.types.dim_expr import ceil_div


def _q6_k_q8_1_prepare_call(raw):
    value = _buffer(raw, "inputs", "value")
    result = _buffer(raw, "outputs", "result")
    k = raw["semantic_attrs"]["k"]
    if type(k) is not int or k <= 0 or k % 512:
        raise CodegenError("Q6_K activation preparation requires complete K512 pairs.")
    for binding, width, dtype, alignment in (
        (value, k, "float32", 4),
        (result, k // 32 * 36, "uint8", 16),
    ):
        abi = binding["abi"]
        if (
            _static_shape(abi, "logical_shape") != (1, width)
            or _static_shape(abi, "local_capacity_shape") != (1, width)
            or abi["scalar_dtype"] != dtype
            or tuple(abi["scalar_storage_strides"]) != (width, 1)
            or abi["alignment_bytes"] < alignment
            or abi["pool_byte_offset"] % alignment
        ):
            raise CodegenError("Q6_K activation preparation requires dense aligned scalar input and output.")
    return {
        "value": _pointer(value),
        "result": _pointer(result),
        "k": k,
        "task_partition": {
            "tasks_per_owner": k // 128,
            "disjoint_writes": True,
            "owner_extent": k // 32,
            "task_extent": 4,
        },
    }


def _batched_q6_k_call(raw):
    value = _buffer(raw, "inputs", "value")
    weight = _buffer(raw, "inputs", "weight")
    paired = raw["semantic_attrs"].get("paired_swiglu", False)
    params = raw["parameters"]
    packed_k = params.get("verify_q8_input_k")
    m, k_dim = _logical_dimensions(value["abi"])
    k = packed_k or k_dim.fixed_value
    split_width = params.get("verify_output_width")
    q8_output = params.get("verify_q8_output")
    result = None if split_width else _buffer(raw, "outputs", "result" if q8_output is None else "result_0")
    n = split_width or _scalar_logical_axis_extent(result["abi"], -1)
    weight_rows = n * (2 if paired else 1)
    row_bytes = k // 256 * 210
    active_rows = emit_active_extent((result or value)["abi"], 0)
    bindings = [(weight, (weight_rows, row_bytes), row_bytes)]
    if not packed_k:
        bindings.append((value, (m.maximum, k), k))
    if result is not None:
        bindings.append((result, (m.maximum, _logical_dimensions(result["abi"])[1].fixed_value), n))
    for binding, shape, row_stride in bindings:
        abi = binding["abi"]
        if (_static_shape(abi, "local_capacity_shape") != shape
                or tuple(abi["scalar_storage_strides"]) != (row_stride, abi.get("scalar_lane_count", 1))):
            raise CodegenError("SM120 Q6_K MMA requires contiguous chip-local projection rows.")
    columns = params["tile_n"] // (2 if paired else 1)
    tasks = ceil_div(m, params["tile_m"]) * (-(-n // columns))
    recipe = TaskLaunchRecipe.from_data(params["task_mapping"])
    if recipe != TaskLaunchRecipe(tasks, 1, "ordinary") or emit_active_extent(value["abi"], 0) != active_rows:
        raise CodegenError("SM120 Q6_K MMA launch must cover all active projection rows.")
    if params.get("verify_m8"):
        from flagmega.ir.schemas.states.speculative_verify import MAX_SMALL_T
        from flagmega.ir.types.dim_expr import is_bounded_rows

        if not is_bounded_rows(m, max_rows=MAX_SMALL_T) or k % 512:
            raise CodegenError("SM120 Q6_K verification requires bounded contiguous rows and paired K256 blocks.")
        tile_n = 8 if n >= 1024 else 4
        warps, token_tiles, epilogue = 4, 1, {}
        if q8_output is not None:
            if not paired or n % 32 or split_width:
                raise CodegenError("Q8_1 output requires complete SwiGLU tiles.")
            tile_n, warps = 32, 8
            token_tiles = 2 if params.get("verify_q8_token_quads") else 1
            out = verify_q8_planes(_buffer(raw, "outputs", f"result_{q8_output}"), n)
            epilogue = {"out_q8_words": out["q8_words"], "out_q8_scales": out["q8_scales"]}
        planes = verify_q8_planes(value, k) if packed_k else {
            "q8_words": _pointer(_buffer(raw, "workspaces", "q8_words")),
            "q8_scales": _pointer(_buffer(raw, "workspaces", "q8_scales")),
        }
        unroll, preload, maxnreg = q6_k_m8_tuning(n, k, paired)
        return {
            "value": _pointer(value), "weight": _pointer(weight), "result": _pointer(result) if result else "None",
            "q6_unroll": unroll, "q6_preload": preload, "q6_maxnreg": maxnreg,
            **planes, "verify_q8_input": bool(packed_k), "verify_splits": verify_split_outputs(raw, n, row_axis=m),
            "verify_tokens": active_rows, "verify_groups": -(-m.maximum // 8),
            "q6_tile_n": tile_n, "q6_warps": warps, "q6_token_quads": token_tiles == 2, **epilogue,
            "n": n, "k": k, "paired_swiglu": paired, "q6_verify_m8": True, "weight_encoding": "Q6_K",
            "prefill_recipe": TaskLaunchRecipe(
                ceil_div(m, 8) * (token_tiles * -(-n // tile_n)), 1, "ordinary",
            ).to_data(),
        }
    dense_value = _buffer(raw, "workspaces", "dense_value")
    dense_weight = _buffer(raw, "workspaces", "dense_weight")
    affine = m.maximum >= 256 and q6_k_affine_projection(n, k, paired)
    direct_bf16 = False
    for scratch, shape in ((dense_value, (m.maximum, k)), (dense_weight, (weight_rows, k))):
        if scratch is dense_value and affine and scratch["abi"]["scalar_dtype"] == "uint8":
            abi = scratch["abi"]
            shape = _static_shape(abi, "local_capacity_shape")
            strides = tuple(abi["scalar_storage_strides"])
            row_bytes = q6_k_affine_row_bytes(k)
            direct_bf16 = shape == (m.maximum, row_bytes) and strides == (row_bytes, 1)
            legacy = shape == (q6_k_affine_value_bytes(m.maximum, k),) and strides == (1,)
            if not (direct_bf16 or legacy) or abi["pool_byte_offset"] % 16:
                raise CodegenError("SM120 affine Q6_K requires aligned byte scratch for codes and scales.")
            continue
        if (scratch["abi"]["scalar_dtype"] != "bfloat16"
                or _static_shape(scratch["abi"], "local_capacity_shape") != shape
                or tuple(scratch["abi"]["scalar_storage_strides"]) != (k, 1)):
            raise CodegenError("SM120 Q6_K MMA requires contiguous BF16 scratch.")
    legacy_unpack_tasks = -(-weight_rows // 8) * (k // 256) + -(-(m.maximum * k) // 1024)
    if params["unpack_tasks"] != legacy_unpack_tasks:
        raise CodegenError("SM120 Q6_K unpack launch must cover both operands.")
    tile = q6_k_prefill_tile(n, k, paired)
    # Unpaired 128-row tiles spill with deeper software pipelining.
    stages = params["stages"] if paired or tile[0] < 128 else 1
    return {
        "value": _pointer(value), "weight": _pointer(weight), "result": _pointer(result) if result else "None",
        "splits": verify_split_outputs(raw, n, row_axis=m),
        "dense_value": _pointer(dense_value), "dense_weight": _pointer(dense_weight),
        "n": n, "k": k, "active_rows": active_rows, "paired_swiglu": paired, "prefill_stages": stages,
        "q6_k_unpack_tasks": q6_k_unpack_tasks(m.maximum, n, k, paired),
        "q6_k_unpack_recipe": q6_k_direct_unpack_recipe(m, n, k, paired).to_data() if direct_bf16 else None,
        "unpack_rows": Q6_K_UNPACK_ROWS, "cast_block": Q6_K_CAST_BLOCK,
        "prefill_tile": tile, "weight_encoding": "Q6_K",
        "q6_k_affine": affine, "q6_k_direct_bf16": direct_bf16,
        "q6_k_max_rows": m.maximum,
        "prefill_recipe": prefill_projection_recipe(m, n, tile, paired).to_data(),
    }
