# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Triton operand contract."""

from __future__ import annotations

import itertools
from collections.abc import Mapping
from math import prod

from flagmega.codegen.triton.layout.physical_access import (
    emit_global_scalar_offset,
    emit_local_scalar_offset,
    emit_logical_coordinate,
)
from flagmega.codegen.triton.renderers.common import (
    _contiguous_vector_strides,
    _semantic_weight_block_shape,
    _static_shape,
)
from flagmega.errors import CodegenError, IRSchemaError
from flagmega.ir import local_shard_descriptor, type_from_data
from flagmega.ir.formats.block_scaled import (
    NATIVE_ACTIVATION_QUANTIZATIONS,
    block_scaled_mma_supports_precision,
    normalize_block_scaled_precision,
)

Q8_1_RECORD_BYTES = 36


def _require_native_activation(precision, value_abis, owner: str) -> bool:
    """True for an activation quantization that native GGUF weights define (Hexagon); its activations are scalar."""
    if precision.get("activation_quantization") not in NATIVE_ACTIVATION_QUANTIZATIONS:
        return False
    if any(abi["scalar_dtype"] not in {"float16", "bfloat16", "float32"} or int(abi.get("scalar_lane_count", 1)) != 1
           for abi in value_abis):
        raise CodegenError(f"{owner} native activation quantization requires scalar F16/BF16/F32 activations.")
    return True


def _native_gguf_row_start(
    weight_abi: Mapping[str, object],
    local_n: str,
    owner: str,
    *,
    bounded_vars=None,
) -> str:
    """Element offset of K = 0 of a native GGUF weight row.

    Native GGUF GEMVs walk a whole packed row from its first block. A
    canonical-global weight is addressed at its global row with K = 0, so an
    owner's K shard of the weight does not move the start of the row. Compact
    and other local storage must hold each owner's complete K row.
    """
    if str(weight_abi.get("coordinate_space")) == "canonical_global":
        row = emit_logical_coordinate(weight_abi, 0, (local_n, "0"))
        return emit_global_scalar_offset(weight_abi, (row, "0"), bounded_vars=bounded_vars)
    if _static_shape(weight_abi, "local_capacity_shape")[-1] != _static_shape(weight_abi, "logical_shape")[-1]:
        raise CodegenError(f"{owner} requires each owner to store complete K rows of its native GGUF weight.")
    _require_complete_active_k_rows(weight_abi, owner)
    return emit_local_scalar_offset(weight_abi, (local_n, "0"), bounded_vars=bounded_vars)


def _require_complete_active_k_rows(weight_abi: Mapping[str, object], owner: str) -> None:
    """Reject a local native GGUF weight unless every executing owner holds whole K rows.

    Capacity alone does not prove this: a block-cyclic K split can give every
    owner a full-row allocation while some owners hold an empty K shard. The
    kernel would still walk the whole row there, so check the active K extent
    of every owner whose shard has active rows.
    """
    data = weight_abi.get("distributed_type")
    if not isinstance(data, Mapping) or data.get("kind") != "distributed":
        return
    distributed = type_from_data(data)
    row_bytes = _static_shape(weight_abi, "logical_shape")[-1]
    for coordinates in itertools.product(*(range(extent) for extent in distributed.placement.hierarchy)):
        active = local_shard_descriptor(distributed, coordinates).active_shape
        rows, k_extent = active[0], active[-1]
        if rows.is_fixed and rows.fixed_value == 0:
            continue
        if not k_extent.is_fixed or k_extent.fixed_value != row_bytes:
            raise CodegenError(
                f"{owner} requires each executing owner to hold a complete active K row of its native GGUF "
                f"weight; owner {coordinates} holds {k_extent} of {row_bytes} bytes."
            )


def _validate_block_fp8_operands(
    raw, encoding, value_abi, scale_abi, weight, scale, value_shape, value_domain, result_abi,
    lanes, global_k_size, weight_n_size, output_dtype, prequantized, *,
    paired_swiglu, local_m, global_n_size, output_domain,
):
    activation_extent = global_k_size
    row_bytes = None
    if prequantized:
        if (value_shape != (1, activation_extent) or value_abi["scalar_dtype"] != "uint8"
                or activation_extent <= 0 or activation_extent % (16 * Q8_1_RECORD_BYTES)
                or tuple(value_abi["scalar_storage_strides"]) != (activation_extent, 1)
                or value_abi["alignment_bytes"] < 16 or value_abi["pool_byte_offset"] % 16
                or tuple(result_abi["scalar_storage_strides"]) != (global_n_size, prod(lanes))
                or output_dtype != "float32"):
            raise CodegenError("Prepared Q6_K requires dense aligned Q8_1 input and float32 output.")
        global_k_size = activation_extent // Q8_1_RECORD_BYTES * 32
    block_n, block_k = _semantic_weight_block_shape(
        raw,
        scales=(scale_abi, ),
        global_n=weight_n_size,
        global_k=global_k_size,
        owner="TIR block-FP8",
    )
    if (encoding not in (None, "NVFP4", "IQ4_XS", "Q4_0", "Q4_0X8", "Q4_1", "Q4_K", "Q5_0", "Q5_K", "Q8_0", "Q6_K")
            and not (raw.get("platform") == "ascend" and encoding == "IQ4_NL")):
        raise CodegenError(f"Unsupported native GGUF weight encoding {encoding!r}.")
    try:
        precision = normalize_block_scaled_precision(raw["semantic_attrs"], "TIR block-FP8")
    except IRSchemaError as error:
        raise CodegenError(str(error)) from error
    q8_activations = precision.get("activation_quantization") == "q8_1_rne"
    if q8_activations and (encoding != "IQ4_XS" or value_abi["scalar_dtype"] != "bfloat16"
                           or int(value_abi.get("scalar_lane_count", 1)) != 1):
        raise CodegenError("TIR block-FP8 q8_1_rne activations require scalar BF16 activations and IQ4_XS weights.")
    _require_native_activation(precision, (value_abi,), "TIR block-FP8")
    int8_weight_only = (encoding is None and weight["abi"]["scalar_dtype"] in {"int8", "uint8"}
                        and precision == {"activation_quantization": "none"})
    if paired_swiglu and not (encoding == "Q6_K" and prequantized) and (not int8_weight_only or local_m != 1
                         or output_domain["capacity"] != global_n_size
                         or _static_shape(weight["abi"], "local_capacity_shape") != (weight_n_size, global_k_size)
                         or _contiguous_vector_strides(weight) != (global_k_size, 1)
                         or _contiguous_vector_strides(scale) != (global_k_size // 128, 1)):
        raise CodegenError("Paired INT8 SwiGLU requires a single activation row and contiguous gate/up matrices.")
    scale_dtypes = {"float16", "float32"} if int8_weight_only else {"float32"}
    if precision and encoding is None and (value_abi["scalar_dtype"] not in {"float16", "bfloat16", "float32"}
                      or (weight["abi"]["scalar_dtype"] != "float8_e4m3fn" and not int8_weight_only)
                      or scale_abi["scalar_dtype"] not in scale_dtypes
                      or int(value_abi.get("scalar_lane_count", 1)) != 1
                      or int(scale_abi.get("scalar_lane_count", 1)) != 1):
        raise CodegenError("TIR block-FP8 precision overrides require scalar F16/BF16/F32 activations, "
                           "FP8 codes with FP32 scales or INT8 codes with FP16 or FP32 scales.")
    if precision.get("activation_quantization") == "dynamic_fp8_sm90" and value_abi["scalar_dtype"] != "bfloat16":
        raise CodegenError("SM90 reciprocal activation quantization requires scalar BF16 input.")
    if raw.get("variant") in {"mma", "cooperative_wgmma"} and not block_scaled_mma_supports_precision(
            precision, value_abi["scalar_dtype"], block_k=block_k):
        raise CodegenError("TIR block-FP8 MMA does not support the declared computation precision.")
    dequant_mma_splits = raw["parameters"].get("dequant_mma_splits", 1)
    if (type(dequant_mma_splits) is not int or dequant_mma_splits <= 0
            or dequant_mma_splits & (dequant_mma_splits - 1)):
        raise CodegenError("TIR block-FP8 dequant_mma_splits must be a positive power of two.")
    if dequant_mma_splits != 1 and (
            raw.get("variant") != "mma" or precision.get("activation_quantization") != "none"
            or value_domain["capacity"] % (dequant_mma_splits * block_k)):
        raise CodegenError("TIR block-FP8 dequant_mma_splits requires complete dequantized MMA scale blocks.")
    if encoding is not None and encoding != "NVFP4":
        from flagmega.ir.formats.quantized import BLOCK_BYTES, block_elements

        if value_domain["capacity"] != activation_extent:
            raise CodegenError("Native GGUF quantized GEMV requires an unsharded K axis.")
        block_elements_k = block_elements(encoding)
        weight_abi = weight["abi"]
        block_bytes = BLOCK_BYTES[encoding]
        if (raw["parameters"].get("planar_q4_0_split_k")
                or raw["parameters"].get("planar_q4_layout") == "tiled_transposed_f16_codes"):
            if encoding != "Q4_0":
                raise CodegenError("FP16-code Ascend GEMV requires Q4_0 weights.")
            block_bytes = 2 * (block_bytes - 2) + 2
        row_bytes = global_k_size // block_elements_k * block_bytes
        if (global_k_size % block_elements_k or weight_abi["scalar_dtype"] != "uint8"
                or _static_shape(weight_abi, "logical_shape") != (weight_n_size, row_bytes)
                or tuple(weight_abi["scalar_storage_strides"])[-1] != 1):
            raise CodegenError(f"{encoding} GEMV requires complete K{block_elements_k} blocks in contiguous "
                               "UINT8 rows.")
    return global_k_size, block_n, block_k, precision, row_bytes, int8_weight_only


def _scaled_accumulation_mode(raw, activation_quantization, block_k):
    """Validate a selected promotion schedule independently of FP8 storage.

    The FMA schedule combines both scales before promoting each raw MMA tile.
    Dequantized BF16 GEMM has no scaled promotion and keeps its own accumulator.
    """
    mode = raw["parameters"].get("scaled_accumulation", "compensated")
    if not isinstance(mode, str) or mode not in {"compensated", "fma"}:
        raise CodegenError("TIR scaled_accumulation must be compensated or fma.")
    cooperative = raw.get("family") in {"block_fp8", "matmul_glu"} and raw.get("variant") == "cooperative_wgmma"
    if mode == "fma" and (
        raw.get("variant") != "mma"
        and not cooperative
        or activation_quantization not in {"none", "dynamic_fp8_sm90"}
        or activation_quantization == "dynamic_fp8_sm90"
        and block_k < 32
    ):
        raise CodegenError("TIR scaled FMA requires SM90 MMA quantization and a complete MMA tile.")
    return mode


_BLOCK_FP8_LOCALS = (
    "projected",
    "linear_row",
    "local_n_tile",
    "local_n_start",
    "local_n_offsets",
    "n_mask",
    "weight_rows",
    "scale_rows",
    "destination_offsets",
)


_MATMUL_GLU_LOCALS = (
    "linear_row",
    "local_n_tile",
    "local_n_start",
    "local_n_offsets",
    "n_mask",
    "weight_rows",
    "up_weight_rows",
    "scale_rows",
    "destination_offsets",
    "glu_gate",
    "glu_up",
    # Tile-queue hook locals.
    "queue_counter",
    "queue_tile",
    "queue_step",
    "queue_next",
    "queue_claim",
    "queue_rows",
)
