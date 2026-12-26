# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Triton fp8 glu."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from math import prod

from flagmega.codegen.triton.layout.physical_access import (
    emit_active_extent,
    emit_global_scalar_offset,
    emit_local_scalar_offset,
    emit_logical_coordinate,
)
from flagmega.codegen.triton.renderers.common import (
    _MAX_OWNER_LOCAL_ROWS,
    _buffer,
    _call_runtime_arguments,
    _pointer,
    _scalar_last_axis_domain,
    _scalar_logical_axis_extent,
    _semantic_weight_block_shape,
    _static_shape,
)
from flagmega.codegen.triton.renderers.quantized.block_fp8.operand_contract import (
    _MATMUL_GLU_LOCALS,
    _native_gguf_row_start,
    _require_native_activation,
    _scaled_accumulation_mode,
)
from flagmega.errors import CodegenError, IRSchemaError
from flagmega.ir.formats.block_scaled import normalize_glu_activation_quantization
from flagmega.ir.formats.quantized import BLOCK_BYTES, block_elements


def _grid_addressable(abi: Mapping[str, object]) -> bool:
    """Whether every block of the grid can address any element of the buffer.

    The buffer must expose canonical logical coordinates and live in one memory
    instance shared by the whole chip, not in a per-block or per-die copy.
    """
    return (
        str(abi.get("coordinate_space")) == "canonical_global"
        and str(abi.get("memory_sharing_scope", "chip")) == "chip"
        and str(abi.get("pool_scope", "chip")) != "block"
        and int(abi.get("scalar_lane_count", 1)) == 1
    )


def _native_glu_global_rows(gate_abi, up_abi, result_abi, row: str, global_n_size: int) -> dict[str, object] | None:
    """Global-row addressing of a native GGUF MatMulGlu, when every block may use it.

    A schedule that hands any output row to any block (the tile-queue hook)
    needs both weights and the result to be grid-addressable. Each buffer is
    addressed through its own ABI, so gate and up keep independent layouts.
    """
    if not all(_grid_addressable(abi) for abi in (gate_abi, up_abi, result_abi)):
        return None
    if len(_static_shape(result_abi, "logical_shape")) != 2 or _static_shape(result_abi, "logical_shape")[0] != 1:
        return None
    return {
        "total": global_n_size,
        "row": row,
        "gate_weight_row_offset": emit_global_scalar_offset(gate_abi, (row, "0")),
        "up_weight_row_offset": emit_global_scalar_offset(up_abi, (row, "0")),
        "destination_offset": emit_global_scalar_offset(result_abi, ("0", row)),
    }


def _scoped_local_names(raw, names: Sequence[str]) -> dict[str, str]:
    """Map each kernel-local name to one that no bound argument of ``raw`` uses.

    A rendered call function binds its parameters to runtime argument names
    taken from editable IR values. A local that reuses one of them would
    rebind that argument, so a clashing local gets the first free ``_<n>``
    suffix instead.
    """
    taken = set(_call_runtime_arguments(raw))
    scoped: dict[str, str] = {}
    for name in names:
        candidate, suffix = name, 0
        while candidate in taken:
            suffix += 1
            candidate = f"{name}_{suffix}"
        taken.add(candidate)
        scoped[name] = candidate
    return scoped


def _matmul_glu_call(raw) -> dict[str, object]:
    value = _buffer(raw, "inputs", "value")
    gate_weight = _buffer(raw, "inputs", "gate_weight")
    up_weight = _buffer(raw, "inputs", "up_weight")
    gate_scale = _buffer(raw, "inputs", "gate_scale")
    up_scale = _buffer(raw, "inputs", "up_scale")
    result = _buffer(raw, "outputs", "result")
    value_shape = _static_shape(value["abi"], "logical_shape")
    value_local = _static_shape(value["abi"], "local_capacity_shape")
    result_abi = result["abi"]
    result_local = _static_shape(result_abi, "local_capacity_shape")
    if len(value_shape) != 2 or len(result_local) != 2:
        raise CodegenError("TIR MatMulGlu renderer requires rank-two GEMV buffers.")
    local_names = _scoped_local_names(raw, _MATMUL_GLU_LOCALS)
    local_n = local_names["local_n_offsets"]
    # Same row contract as block_fp8: the SIMT template replays decode-1's K
    # order once per owner-local row; every other variant stays single-row.
    local_m = prod(result_local[:-1], start=1)
    active_rows = emit_active_extent(result_abi, 0)
    dynamic_rows = result_abi.get("active_shape_data") and active_rows != str(local_m)
    multirow_capable = raw.get("family") == "matmul_glu" and raw.get("variant") == "simt"
    if local_m != 1 and not multirow_capable:
        raise CodegenError(
            f"TIR MatMulGlu {raw.get('variant')!r} variant requires exactly one owner-local row; got {local_m}."
        )
    if local_m > _MAX_OWNER_LOCAL_ROWS and not dynamic_rows and raw.get("platform") != "hexagon":
        raise CodegenError(f"TIR MatMulGlu supports at most {_MAX_OWNER_LOCAL_ROWS} owner-local rows; got {local_m}.")
    if local_m != 1 and prod(value_local[:-1], start=1) != local_m:
        raise CodegenError("TIR MatMulGlu activation/result owner-local rows must match.")
    row_coordinate = local_names["linear_row"] if local_m != 1 else None
    output_domain = _scalar_last_axis_domain(
        result_abi, local_n, owner="TIR MatMulGlu output", row_coordinate=row_coordinate
    )
    value_domain = _scalar_last_axis_domain(
        value["abi"], "0", owner="TIR MatMulGlu activation", row_coordinate=row_coordinate
    )
    global_n = emit_logical_coordinate(result_abi, 1, ("0", local_n))
    global_k_size = _scalar_logical_axis_extent(value["abi"], -1)
    global_n_size = _scalar_logical_axis_extent(result_abi, -1)
    block_n, block_k = _semantic_weight_block_shape(
        raw,
        scales=(gate_scale["abi"], up_scale["abi"]),
        global_n=global_n_size,
        global_k=global_k_size,
        owner="TIR MatMulGlu",
    )
    gate_encoding = raw.get("semantic_attrs", {}).get("gate_weight_encoding")
    up_encoding = raw.get("semantic_attrs", {}).get("up_weight_encoding")
    if gate_encoding != up_encoding:
        raise CodegenError("Native GGUF MatMulGlu requires matching gate/up encodings.")
    supported = (None, *BLOCK_BYTES) if raw.get("platform") in {"cpu", "hexagon"} else (None, "IQ4_XS", "Q4_K")
    if gate_encoding not in supported:
        raise CodegenError(f"Unsupported native GGUF MatMulGlu encoding {gate_encoding!r}.")
    try:
        precision = normalize_glu_activation_quantization(raw.get("semantic_attrs", {}), "TIR MatMulGlu")
    except IRSchemaError as error:
        raise CodegenError(str(error)) from error
    q8_activations = precision.get("activation_quantization") == "q8_1_rne"
    if q8_activations and (
        gate_encoding != "IQ4_XS"
        or value["abi"]["scalar_dtype"] != "bfloat16"
        or int(value["abi"].get("scalar_lane_count", 1)) != 1
    ):
        raise CodegenError("TIR MatMulGlu q8_1_rne activations require scalar BF16 activations and IQ4_XS weights.")
    native_activations = _require_native_activation(precision, (value["abi"],), "TIR MatMulGlu")
    if (
        precision
        and not (q8_activations or native_activations)
        and (
            value["abi"]["scalar_dtype"] != "bfloat16"
            or int(value["abi"].get("scalar_lane_count", 1)) != 1
            or any(weight["abi"]["scalar_dtype"] != "float8_e4m3fn" for weight in (gate_weight, up_weight))
            or any(
                scale["abi"]["scalar_dtype"] != "float32" or int(scale["abi"].get("scalar_lane_count", 1)) != 1
                for scale in (gate_scale, up_scale)
            )
        )
    ):
        raise CodegenError("SM90 reciprocal MatMulGlu requires scalar BF16 activations, FP8 weights and FP32 scales.")
    if gate_encoding is not None:
        elements = block_elements(gate_encoding)
        if global_k_size % elements:
            raise CodegenError(f"Native GGUF quantized MatMulGlu requires K divisible by {elements}.")
        if value_domain["capacity"] != global_k_size:
            # The packed kernel walks whole GGUF blocks from K = 0.
            raise CodegenError("Native GGUF quantized MatMulGlu requires an unsharded K axis.")
    # Each UINT8 row of a native GGUF weight holds one output row's packed blocks,
    # and the gate and up weights may be stored in different owner-local layouts.
    if gate_encoding is None:
        weight_row_offset = emit_local_scalar_offset(gate_weight["abi"], (local_n, "0"))
        up_weight_row_offset = emit_local_scalar_offset(up_weight["abi"], (local_n, "0"))
    else:
        weight_row_offset = _native_gguf_row_start(gate_weight["abi"], local_n, "Native GGUF quantized MatMulGlu")
        up_weight_row_offset = _native_gguf_row_start(up_weight["abi"], local_n, "Native GGUF quantized MatMulGlu")
    context = {
        "value": _pointer(value),
        "value_row": (_pointer(value) if local_m == 1 else f"({_pointer(value)} + ({value_domain['offset']}))"),
        "local_m": local_m,
        **({"active_rows": active_rows} if dynamic_rows else {}),
        "local_names": local_names,
        "gate_weight": _pointer(gate_weight),
        "up_weight": _pointer(up_weight),
        "gate_scale": _pointer(gate_scale),
        "up_scale": _pointer(up_scale),
        "result": _pointer(result),
        "local_n_capacity": result_local[-1],
        "active_n": emit_active_extent(result_abi, 1),
        "global_n": global_n,
        "weight_row_offset": weight_row_offset,
        "up_weight_row_offset": up_weight_row_offset,
        "gate_clamp_max": repr(raw.get("semantic_attrs", {}).get("gate_clamp_max")),
        "up_clamp": repr(raw.get("semantic_attrs", {}).get("up_clamp")),
        "scaled_accumulation": _scaled_accumulation_mode(
            raw, precision.get("activation_quantization", "dynamic_fp8"), block_k
        ),
        "activation_quantization": precision.get("activation_quantization", "dynamic_fp8"),
        "scale_row_offset": emit_global_scalar_offset(
            gate_scale["abi"],
            (f"({global_n}) // {block_n}", "0"),
        ),
        "destination_offset": output_domain["offset"],
        "n_mask": (f"{local_n} < ({emit_active_extent(result_abi, 1)})" if local_m == 1 else output_domain["active"]),
        "global_rows": (
            _native_glu_global_rows(
                gate_weight["abi"], up_weight["abi"], result_abi, local_names["queue_rows"], global_n_size
            )
            if gate_encoding is not None and local_m == 1
            else None
        ),
        "k": global_k_size,
        "block_k": block_k,
        "tile_n": int(raw["parameters"]["tile_n"]),
        "weight_encoding": gate_encoding,
    }
    if local_m > 1:
        context["source_row_offset"] = value_domain["offset"]
    if raw.get("variant") == "cooperative_wgmma":
        from flagmega.codegen.triton.renderers.quantized.block_fp8.matmul_glu_cooperative import cooperative_glu_context

        return cooperative_glu_context(
            raw,
            context,
            {
                "value": value,
                "gate_weight": gate_weight,
                "up_weight": up_weight,
                "gate_scale": gate_scale,
                "up_scale": up_scale,
            },
            result,
        )
    return context


def expand_sm120_prefill_projection(program, launch):
    from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe

    calls = program["render_calls"]
    if not any(call.get("prefill_recipe") for call in calls):
        yield program, launch
        return
    if (len(calls) != 1 or len(program["entry_events"]) != 1 or program["device_functions"]
            or program["pipeline_schedule"] is not None or launch["requires_grid_wide_sync"]
            or "launch_recipe" not in launch):
        raise CodegenError("SM120 prefill projection requires an isolated kernel.")
    call, = calls
    parent = program["symbol"]
    if call.get("hc8_splits"):
        grid = [call["tiles_n"], call["hc8_splits"], 1]
        geometry = {"symbol": f"{parent}_split", "grid": grid}
        split = {**launch, **geometry}
        del split["launch_recipe"]
        split.pop("task_owner_partition", None)
        yield ({**program, **geometry, "phased_parent": parent,
                "render_calls": [{**call, "hc8_split_compute": True}]}, split)
        recipe = TaskLaunchRecipe.from_data(call["prefill_recipe"])
        geometry = {"grid": list(recipe.grid_upper_bound)}
        yield {**program, **geometry}, {**launch, **geometry, "launch_recipe": recipe.to_data()}
        return
    if call.get("q6_verify_m8"):
        if not call.get("verify_q8_input"):
            grid = [call["k"] // 128, call["verify_groups"], 1]
            geometry = {"symbol": f"{parent}_prepare", "grid": grid, "num_warps": 4}
            prepare = {**launch, **geometry}
            del prepare["launch_recipe"]
            prepare.pop("task_owner_partition", None)
            yield ({**program, **geometry, "phased_parent": parent,
                    "render_calls": [{**call, "verify_prepare": True}]}, prepare)
        recipe = TaskLaunchRecipe.from_data(call["prefill_recipe"])
        geometry = {"grid": list(recipe.grid_upper_bound), "num_warps": call["q6_warps"]}
        if call["q6_maxnreg"] is not None:
            geometry["maxnreg"] = call["q6_maxnreg"]
        yield {**program, **geometry}, {**launch, **geometry, "launch_recipe": recipe.to_data()}
        return
    for tasks_key, flag_key in (("q6_k_unpack_tasks", "q6_k_unpack"), ("hc8_unpack_tasks", "hc8_unpack")):
        if tasks := call.get(tasks_key):
            unpack_recipe = call.get("q6_k_unpack_recipe") if flag_key == "q6_k_unpack" else None
            grid = TaskLaunchRecipe.from_data(unpack_recipe).grid_upper_bound if unpack_recipe else (tasks, 1, 1)
            geometry = {"symbol": f"{parent}_unpack", "grid": list(grid), "num_warps": 8}
            unpack = {**launch, **geometry}
            del unpack["launch_recipe"]
            if unpack_recipe:
                unpack["launch_recipe"] = unpack_recipe
            unpack.pop("task_owner_partition", None)
            yield ({**program, **geometry, "phased_parent": parent,
                    "render_calls": [{**call, flag_key: True}]}, unpack)
            break
    recipe = TaskLaunchRecipe.from_data(call["prefill_recipe"])
    geometry = {"grid": list(recipe.grid_upper_bound)}
    if call.get("hc8_verify_m8"):
        geometry["num_warps"] = 8
    if call.get("q6_k_affine") or (
        call.get("weight_encoding") == "Q6_K" and tuple(call.get("prefill_tile", ())) == (64, 128, 64)
    ):
        geometry["num_warps"] = 8
    yield {**program, **geometry}, {**launch, **geometry, "launch_recipe": recipe.to_data()}
