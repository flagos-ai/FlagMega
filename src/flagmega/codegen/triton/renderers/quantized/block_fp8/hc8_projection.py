# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Triton hc8 projection."""

from __future__ import annotations

from flagmega.abi.programs.prefill_projection import (
    HC8_VERIFY_SPLITS,
    HC8_VERIFY_TILE,
    hc8_affine_projection,
    hc8_prefill_tile,
    hc8_unpack_tasks,
    prefill_projection_recipe,
)
from flagmega.codegen.triton.renderers.common import (
    _buffer,
    _logical_dimensions,
    _pointer,
    _scalar_logical_axis_extent,
    _static_shape,
)
from flagmega.errors import CodegenError
from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe


def _hc8_mma_call(raw):
    from flagmega.codegen.triton.renderers.common import dense_row_abi, dense_token_abi

    value, weight, scale = (_buffer(raw, "inputs", name) for name in ("value", "weight", "weight_scale"))
    result = _buffer(raw, "outputs", "result")
    value_dtype = value["abi"]["scalar_dtype"]
    packed_k = raw["parameters"].get("hc8_packed_value_k")
    allowed = ("uint8",) if packed_k else ("float32", "bfloat16")
    if value_dtype not in allowed:
        raise CodegenError("HC8 MMA activation must match its dense or packed representation.")
    rows, value_width = dense_token_abi(value["abi"], value_dtype)
    k = packed_k or value_width
    if packed_k and value_width != k + 16:
        raise CodegenError("Packed HC8 activation requires four contiguous FP32 scales.")
    abi = result["abi"]
    m_axis, packed_n = _logical_dimensions(abi)
    n = _scalar_logical_axis_extent(abi, -1)
    if (rows == 1 or k % 32 or m_axis != _logical_dimensions(value["abi"])[0]
            or abi["scalar_dtype"] != "float32"
            or _static_shape(abi, "local_capacity_shape") != (m_axis.maximum, packed_n.fixed_value)
            or tuple(abi["scalar_storage_strides"]) != (n, abi["scalar_lane_count"])
            or dense_row_abi(weight["abi"], "uint8") != (n, k)
            or dense_row_abi(scale["abi"], "float16") != (n, k // 32)):
        raise CodegenError("HC8 MMA requires dense FP32/BF16 rows and block-32 INT8 weights.")
    m = _logical_dimensions(value["abi"])[0].maximum
    unpack_tasks = -(-(n * k) // 1024) + -(-(m * k) // 1024)
    if raw["parameters"]["unpack_tasks"] != unpack_tasks:
        raise CodegenError("HC8 unpack launch must cover both operands.")
    if any(buffer["formal"] == "split_partials" for buffer in raw["workspaces"]):
        partials = _buffer(raw, "workspaces", "split_partials")
        parts_abi = partials["abi"]
        if (rows != 8 or not hc8_affine_projection(n, k)
                or _static_shape(parts_abi, "local_capacity_shape") != (HC8_VERIFY_SPLITS, 8, n)
                or parts_abi["scalar_dtype"] != "float32"
                or tuple(parts_abi["scalar_storage_strides"]) != (8 * n, n, 1)):
            raise CodegenError("HC8 split-K requires contiguous FP32 partials for eight rows.")
        return {
            "value": _pointer(value), "weight": _pointer(weight), "scale": _pointer(scale), "result": _pointer(result),
            "split_partials": _pointer(partials), "hc8_splits": HC8_VERIFY_SPLITS,
            "prefill_tile": HC8_VERIFY_TILE,
            "prefill_recipe": TaskLaunchRecipe(-(-(8 * n) // 128), 1, "ordinary").to_data(),
            "rows": rows, "k": k, "n": n, "tiles_n": -(-n // HC8_VERIFY_TILE[1]),
        }
    affine = m >= 256 and hc8_affine_projection(n, k)
    wide_tile = affine and raw["parameters"].get("num_warps") == 8
    tile = hc8_prefill_tile(n, k, affine=wide_tile)
    if packed_k and not affine:
        raise CodegenError("Packed HC8 activation requires the prefill INT8 projection.")
    packed_weight = None
    if packed_k and any(item["formal"] == "prefill_weight" for item in raw["inputs"]):
        binding = _buffer(raw, "inputs", "prefill_weight")
        if dense_row_abi(binding["abi"], "uint8") != (n, k + 16):
            raise CodegenError("Packed HC8 weight requires four contiguous FP32 scales.")
        packed_weight = _pointer(binding)
    scratch = {}
    for name, count, required in (
        ("dense_value", m, not packed_k),
        ("dense_weight", n, packed_weight is None),
    ):
        if required:
            operand = _buffer(raw, "workspaces", name)
            if dense_row_abi(operand["abi"], "bfloat16") != (count, k):
                raise CodegenError("HC8 MMA requires contiguous BF16 scratch.")
            scratch[name] = _pointer(operand)
    unpack_tasks = 0
    if affine and not packed_weight:
        unpack_tasks = n if packed_k else hc8_unpack_tasks(m, n)
    # Long-only call frames keep more affine address operands live.
    int8_stages = 2 if m_axis.minimum >= 256 else 3
    return {
        "value": _pointer(value), "weight": _pointer(weight), "scale": _pointer(scale), "result": _pointer(result),
        **scratch,
        "prefill_tile": tile,
        "prefill_recipe": prefill_projection_recipe(m_axis, n, tile).to_data(),
        "hc8_affine": affine,
        **({"hc8_int8_stages": int8_stages} if wide_tile else {}),
        "hc8_max_rows": m,
        "hc8_unpack_tasks": unpack_tasks, "hc8_packed_weight": packed_weight,
        "hc8_packed_value": bool(packed_k),
        "rows": rows, "k": k, "n": n, "tiles_n": -(-n // tile[1]),
        "weight_encoding": None,
    }
