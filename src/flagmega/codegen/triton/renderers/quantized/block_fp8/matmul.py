# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Quantized call rendering for bufferized Triton."""

from __future__ import annotations

from math import prod

from flagmega.codegen.triton.layout.physical_access import (
    emit_active_extent,
    emit_global_scalar_offset,
    emit_local_scalar_offset,
)
from flagmega.codegen.triton.renderers.common import (
    _MAX_OWNER_LOCAL_ROWS,
    _buffer,
    _contiguous_vector_strides,
    _pointer,
    _scalar_last_axis_domain,
    _scalar_logical_axis_extent,
    _static_shape,
    _triton_dtype,
)
from flagmega.codegen.triton.renderers.quantized.block_fp8.fp8_glu import _grid_addressable as _grid_addressable
from flagmega.codegen.triton.renderers.quantized.block_fp8.fp8_glu import _matmul_glu_call as _matmul_glu_call
from flagmega.codegen.triton.renderers.quantized.block_fp8.fp8_glu import (
    _native_glu_global_rows as _native_glu_global_rows,
)
from flagmega.codegen.triton.renderers.quantized.block_fp8.fp8_glu import _scoped_local_names as _scoped_local_names
from flagmega.codegen.triton.renderers.quantized.block_fp8.fp8_glu import (
    expand_sm120_prefill_projection as expand_sm120_prefill_projection,
)
from flagmega.codegen.triton.renderers.quantized.block_fp8.hc8_projection import _hc8_mma_call as _hc8_mma_call
from flagmega.codegen.triton.renderers.quantized.block_fp8.iq4_dispatch import (
    _gated_block_fp8_call as _gated_block_fp8_call,
)
from flagmega.codegen.triton.renderers.quantized.block_fp8.iq4_dispatch import _iq4_dp4a_context as _iq4_dp4a_context
from flagmega.codegen.triton.renderers.quantized.block_fp8.iq4_dispatch import (
    _iq4_projection_alignment as _iq4_projection_alignment,
)
from flagmega.codegen.triton.renderers.quantized.block_fp8.iq4_dispatch import (
    _iq4_row_task_context as _iq4_row_task_context,
)
from flagmega.codegen.triton.renderers.quantized.block_fp8.iq4_dispatch import (
    _iq4_schedule_context as _iq4_schedule_context,
)
from flagmega.codegen.triton.renderers.quantized.block_fp8.native_fp8 import (
    _configure_native_block_fp8 as _configure_native_block_fp8,
)
from flagmega.codegen.triton.renderers.quantized.block_fp8.native_fp8 import (
    _configure_planar_vocab as _configure_planar_vocab,
)
from flagmega.codegen.triton.renderers.quantized.block_fp8.operand_contract import (
    _BLOCK_FP8_LOCALS as _BLOCK_FP8_LOCALS,
)
from flagmega.codegen.triton.renderers.quantized.block_fp8.operand_contract import (
    _MATMUL_GLU_LOCALS as _MATMUL_GLU_LOCALS,
)
from flagmega.codegen.triton.renderers.quantized.block_fp8.operand_contract import (
    Q8_1_RECORD_BYTES as Q8_1_RECORD_BYTES,
)
from flagmega.codegen.triton.renderers.quantized.block_fp8.operand_contract import (
    _native_gguf_row_start as _native_gguf_row_start,
)
from flagmega.codegen.triton.renderers.quantized.block_fp8.operand_contract import (
    _require_complete_active_k_rows as _require_complete_active_k_rows,
)
from flagmega.codegen.triton.renderers.quantized.block_fp8.operand_contract import (
    _require_native_activation as _require_native_activation,
)
from flagmega.codegen.triton.renderers.quantized.block_fp8.operand_contract import (
    _scaled_accumulation_mode as _scaled_accumulation_mode,
)
from flagmega.codegen.triton.renderers.quantized.block_fp8.operand_contract import (
    _validate_block_fp8_operands as _validate_block_fp8_operands,
)
from flagmega.codegen.triton.renderers.quantized.block_fp8.platforms.ascend.c220.matmul import (
    _configure_ascend_block_fp8 as _configure_ascend_block_fp8,
)
from flagmega.codegen.triton.renderers.quantized.block_fp8.q6_verify import _batched_q6_k_call as _batched_q6_k_call
from flagmega.codegen.triton.renderers.quantized.block_fp8.q6_verify import (
    _q6_k_q8_1_prepare_call as _q6_k_q8_1_prepare_call,
)
from flagmega.codegen.triton.renderers.quantized.block_fp8.weight_only import (
    _configure_amd_q4_0x8_wmma as _configure_amd_q4_0x8_wmma,
)
from flagmega.codegen.triton.renderers.quantized.block_fp8.weight_only import (
    _configure_weight_only_gemv as _configure_weight_only_gemv,
)
from flagmega.errors import CodegenError


def _block_fp8_call(raw) -> dict[str, object]:
    if raw["variant"] == "prefill_mma":
        return _batched_q6_k_call(raw)
    if raw["variant"] == "hc8_mma":
        return _hc8_mma_call(raw)
    value = _buffer(raw, "inputs", "value")
    weight = _buffer(raw, "inputs", "weight")
    scale = _buffer(raw, "inputs", "weight_scale")
    result = _buffer(raw, "outputs", "result")
    value_abi = value["abi"]
    scale_abi = scale["abi"]
    weight_abi = weight["abi"]
    result_abi = result["abi"]
    encoding = raw["semantic_attrs"].get("weight_encoding")
    lanes = tuple(raw["semantic_attrs"].get("output_lanes", ()))
    output_dtype = raw["semantic_attrs"].get("output_data_type") or value_abi["scalar_dtype"]
    if (
        tuple(result_abi.get("scalar_lane_shape", ())) != lanes
        or int(result_abi.get("scalar_lane_count", 1)) != prod(lanes)
        or result_abi["scalar_dtype"] != output_dtype
    ):
        raise CodegenError("TIR block-FP8 output ABI disagrees with output_lanes or declared output dtype.")
    value_shape = _static_shape(value_abi, "logical_shape")
    value_local = _static_shape(value_abi, "local_capacity_shape")
    result_local = _static_shape(result_abi, "local_capacity_shape")
    if len(value_shape) != 2 or len(result_local) != 2:
        raise CodegenError("TIR block-FP8 renderer requires rank-two GEMV buffers.")
    local_names = _scoped_local_names(raw, _BLOCK_FP8_LOCALS)
    local_n = local_names["local_n_offsets"]
    local_m = prod(result_local[:-1], start=1)
    # A native-GGUF multi-row call (a CPU prefill chunk) may carry any number of
    # token rows; the cpu_worker template quantizes each row once and applies
    # every weight row it reads to all of them, naming its row loop bfp_local_m.
    # Only the C++ CPU path uses that name; the Triton SIMT replay (nvidia/amd/
    # ascend) owns a row loop spelled linear_row, so leave those calls untouched.
    native_rows = local_m != 1 and encoding is not None and raw.get("platform") == "cpu"
    if native_rows:
        local_names = {**local_names, "linear_row": "bfp_local_m"}
    # The decode GEMV replays one owner-local row at a time: row r reads its own
    # activation row and walks K in the same order a single-row decode call
    # does. The SIMT template owns that row loop, so only it may accept M>1;
    # every other variant keeps the single-row contract.
    multirow_capable = raw.get("family") == "block_fp8" and raw.get("variant") in ("simt", "q4_wmma")
    active_rows = emit_active_extent(result_abi, 0)
    dynamic_rows = result_abi.get("active_shape_data") and active_rows != str(local_m)
    if local_m != 1 and not multirow_capable and not native_rows:
        raise CodegenError(
            f"TIR block-FP8 {raw.get('variant')!r} variant requires exactly one owner-local row; got {local_m}."
        )
    # IQ4_XS SIMT can replay every row when the row-limited Q8 variants are
    # inapplicable. The native one-row schedules check their shape below.
    if (
        local_m > _MAX_OWNER_LOCAL_ROWS
        and encoding != "IQ4_XS"
        and not dynamic_rows
        and not native_rows
        and raw.get("platform") != "hexagon"
        and raw.get("variant") != "q4_wmma"
    ):
        raise CodegenError(f"TIR block-FP8 supports at most {_MAX_OWNER_LOCAL_ROWS} owner-local rows; got {local_m}.")
    if local_m != 1 and prod(value_local[:-1], start=1) != local_m:
        raise CodegenError("TIR block-FP8 activation/result owner-local rows must match.")
    row_coordinate = local_names["linear_row"] if local_m != 1 else None
    output_domain = _scalar_last_axis_domain(
        result_abi, local_n, owner="TIR block-FP8 output", row_coordinate=row_coordinate
    )
    value_domain = _scalar_last_axis_domain(
        value_abi, "0", owner="TIR block-FP8 activation", row_coordinate=row_coordinate
    )
    global_n = output_domain["global_scalar"]
    global_k_size = _scalar_logical_axis_extent(value_abi, -1)
    global_n_size = _scalar_logical_axis_extent(result_abi, -1)
    paired_swiglu = raw["semantic_attrs"].get("paired_swiglu", False)
    weight_n_size = global_n_size * (2 if paired_swiglu else 1)
    prequantized = raw["parameters"].get("prequantize_q8_1", False)
    global_k_size, block_n, block_k, precision, row_bytes, int8_weight_only = _validate_block_fp8_operands(
        raw, encoding, value_abi, scale_abi, weight, scale, value_shape, value_domain, result_abi,
        lanes, global_k_size, weight_n_size, output_dtype, prequantized,
        paired_swiglu=paired_swiglu, local_m=local_m, global_n_size=global_n_size, output_domain=output_domain,
    )
    # Each UINT8 row of a native GGUF weight holds one output row's packed blocks.
    if encoding is None:
        weight_row = emit_local_scalar_offset(weight["abi"], (local_n, "0"))
    else:
        bounds = {local_n: output_domain["capacity"]} if raw.get("platform") == "ascend" else None
        weight_row = _native_gguf_row_start(
            weight["abi"], local_n, "Native GGUF quantized GEMV", bounded_vars=bounds,
        )
    scale_row = emit_global_scalar_offset(
        scale_abi,
        (f"({global_n}) // {block_n}", f"({value_domain['global_scalar']}) // {block_k}"),
    )
    value_base = f"({_pointer(value)} + ({value_domain['owner_base_offset']}))"
    context = {
        "value": value_base,
        # Row 0 for a single-row call (byte-identical spelling), the loop row's
        # own activation row otherwise.
        "value_row": (value_base if local_m == 1 else f"({_pointer(value)} + ({value_domain['offset']}))"),
        "local_m": local_m,
        **({"active_rows": active_rows} if dynamic_rows else {}),
        "local_names": local_names,
        "local_m_capacity": local_m,
        "weight": _pointer(weight),
        "scale": _pointer(scale),
        "result": _pointer(result),
        "local_n_capacity": output_domain["capacity"],
        "active_n": emit_active_extent(result_abi, 1),
        "n_mask": output_domain["active"],
        "global_n": global_n,
        "weight_row_offset": weight_row,
        "scale_row_offset": scale_row,
        "destination_offset": output_domain["offset"],
        "k": value_domain["capacity"],
        "block_k": block_k,
        "tile_n": int(raw["parameters"]["tile_n"]),
        "weight_encoding": encoding,
        "dequant_mma_splits": raw["parameters"].get("dequant_mma_splits", 1),
        "scaled_accumulation": _scaled_accumulation_mode(
            raw, precision.get("activation_quantization", "dynamic_fp8"), block_k
        ),
        "activation_quantization": precision.get("activation_quantization", "dynamic_fp8"),
        "weight_dequant_type": _triton_dtype(precision["weight_dequant_dtype"])
        if precision.get("weight_dequant_dtype") is not None
        else "None",
    }
    _configure_weight_only_gemv(
        raw, context, encoding, int8_weight_only, weight, scale, value_abi, scale_abi,
        block_n, block_k, global_k_size, global_n_size, weight_n_size, local_m, output_domain, paired_swiglu,
        value_domain,
    )
    if raw["semantic_attrs"].get("int8_plane_screen"):
        n, k = global_n_size, global_k_size
        if (not int8_weight_only or not context["int8_vector_load"] or local_m != 1
                or (n, k) != (248320, 2048) or output_domain["capacity"] != n or value_domain["capacity"] != k
                or _static_shape(weight["abi"], "local_capacity_shape") != (n, k)
                or _contiguous_vector_strides(value) != (k, 1)
                or _contiguous_vector_strides(scale) != (k // block_k, 1)
                or _contiguous_vector_strides(result) != (n, 1)
                or scale_abi["scalar_dtype"] != "float16" or result_abi["scalar_dtype"] != "float32"):
            raise CodegenError("INT8 head screening requires complete aligned contiguous device buffers.")
        slots = {}
        lower = n // 8
        screen_slots = (
            ("upper", "float32", n), ("lower", "float32", lower),
            ("max", "float32", -(-lower // 1024)), ("threshold", "float32", 1),
            ("candidates", "int32", n), ("count", "int32", 1),
        )
        if any(value["formal"] == "screen_final_count" for value in raw["workspaces"]):
            screen_slots += (("final_candidates", "int32", n), ("final_count", "int32", 1))
        for name, dtype, extent in screen_slots:
            binding = _buffer(raw, "workspaces", f"screen_{name}")
            abi = binding["abi"]
            if (_static_shape(abi, "local_capacity_shape") != (extent,)
                    or abi["scalar_dtype"] != dtype or tuple(abi["scalar_storage_strides"]) != (1,)):
                raise CodegenError(f"Invalid INT8 head screen workspace for {name}.")
            slots[name] = _pointer(binding)
        screen_attr = raw["semantic_attrs"].get("int8_plane_screen")
        context.update(int8_plane_screen=slots, screen_lower_size=lower,
                       screen_partial_size=-(-lower // 1024),
                       int8_plane_screen_layout=("dp4a_3_3_2" if screen_attr == "dp4a_3_3_2" else "hi4_mid2_lo2"))
    parameters = raw["parameters"]
    _configure_ascend_block_fp8(
        raw,
        parameters,
        context,
        weight_abi,
        weight,
        value_abi,
        result_abi,
        result,
        value,
        value_domain,
        output_domain,
        global_n_size,
        global_k_size,
        local_m,
        encoding,
        row_bytes,
        result_local,
    )

    return _configure_native_block_fp8(
        raw,
        context,
        weight,
        value_abi,
        result_abi,
        value,
        scale,
        result,
        encoding,
        global_k_size,
        global_n_size,
        local_m,
        row_bytes,
        lanes,
        value_domain,
        output_domain,
        prequantized,
    )
