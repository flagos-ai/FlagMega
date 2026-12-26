# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Triton weight only."""

from __future__ import annotations

from math import prod

from flagmega.codegen.triton.renderers.common import _contiguous_vector_strides, _pointer, _static_shape
from flagmega.codegen.triton.renderers.quantized.block_fp8.operand_contract import _native_gguf_row_start
from flagmega.errors import CodegenError


def _configure_weight_only_gemv(
    raw, context, encoding, int8_weight_only, weight, scale, value_abi, scale_abi,
    block_n, block_k, global_k_size, global_n_size, weight_n_size, local_m, output_domain, paired_swiglu,
    value_domain,
):
    if encoding == "NVFP4":
        from flagmega.codegen.triton.programs.kernel_programs import nvfp4_gemv_schedule
        from flagmega.ir.ops.tensors.transform_weight_storage import NVFP4_GLOBAL_SCALE

        weight_abi = weight["abi"]
        if (not raw["parameters"].get("nvfp4_gemv") or raw["variant"] != "simt"
                or value_domain["capacity"] != global_k_size or global_k_size % 32
                or block_n != 1 or block_k != 16 or weight_abi["scalar_dtype"] != "uint8"
                or _static_shape(weight_abi, "logical_shape") != (global_n_size, global_k_size // 2)
                or tuple(weight_abi["scalar_storage_strides"])[-1] != 1
                or tuple(weight_abi["scalar_storage_strides"])[-2] % 16
                or scale_abi["scalar_dtype"] != "uint8" or tuple(scale_abi["scalar_storage_strides"])[-1] != 1):
            raise CodegenError("SM120 NVFP4 GEMV requires aligned packed rows, block-16 scales and unsharded K.")
        tile, chunk, vec = nvfp4_gemv_schedule(global_k_size, output_domain["capacity"])
        context.update(nvfp4_weight_only=True, nvfp4_tile_n=tile, nvfp4_chunk_k=chunk, nvfp4_vec=vec,
                       nvfp4_rows_per_warp=4 if global_k_size > 4096 else tile,
                       nvfp4_unroll=4 if global_k_size == 8192 and tile == 2 else None,
                       nvfp4_value_stride=value_abi["scalar_storage_strides"][-1],
                       nvfp4_global_scale=NVFP4_GLOBAL_SCALE)
    if int8_weight_only:
        tile_k = min(block_k, context["k"], 128)
        weight_abi = weight["abi"]
        weight_strides = _contiguous_vector_strides(weight)
        vector_load = (
            block_k in (32, 128) and context["k"] % 128 == 0
            and weight_strides == (context["k"], 1)
            and weight_abi["alignment_bytes"] >= 16
            and weight_abi["pool_byte_offset"] % 16 == 0
            and "view_byte_offset" not in weight_abi
        )
        if vector_load:
            tile_k = 128
        context.update(
            int8_weight_only=True,
            int8_shape_tuning=raw["parameters"].get("int8_shape_tuning", False),
            int8_tile_n=min(context["tile_n"], 1 << (context["local_n_capacity"] - 1).bit_length()),
            int8_tile_k=1 << (tile_k - 1).bit_length(),
            int8_weight_stride=weight_strides[-1],
            int8_scale_stride=scale_abi["scalar_storage_strides"][-1],
            int8_value_stride=value_abi["scalar_storage_strides"][-1],
            int8_vector_load=vector_load,
            int8_narrow_offsets=vector_load and weight_n_size * context["k"] <= (1 << 31),
        )
        if paired_swiglu:
            context.update(int8_swiglu_weight_offset=global_n_size * context["k"],
                           int8_swiglu_scale_offset=global_n_size * (context["k"] // block_k))
        # This dispatch parameter also identifies the existing independent LM head task domain.
        if raw["parameters"].get("int8_chunk_k"):
            context["int8_chunk_k"] = raw["parameters"]["int8_chunk_k"]


def _configure_amd_q4_0x8_wmma(
    raw, context, weight, value_abi, result_abi, result, encoding, global_k_size, global_n_size, local_m,
    lanes, value_domain, output_domain,
):
    # One ordinary CTA per 128x128 tile of the whole [M, N] result: dense rows on both sides.
    lane_count = prod(lanes)
    if (encoding != "Q4_0X8" or context["activation_quantization"] != "fp16_operands"
            or value_domain["capacity"] != global_k_size or output_domain["capacity"] != global_n_size
            or global_k_size % 64
            or tuple(value_abi["scalar_storage_strides"]) != (global_k_size, 1)
            or tuple(result_abi["scalar_storage_strides"]) != (global_n_size, lane_count)
            or result_abi["scalar_dtype"] not in ("float32", "float16")):
        raise CodegenError("Q4_0X8 WMMA tiles require dense [M, K] activations and dense [M, N] results.")
    context.update(
        amd_q4_0x8_wmma=True, cpp_task_mapping="independent-cta",
        wmma_tile_m=raw["parameters"]["tile_m"], wmma_tile_n=raw["parameters"]["tile_n"],
        wmma_m=local_m, wmma_n=global_n_size, wmma_k=global_k_size,
        wmma_row_bytes=global_k_size // 256 * 144,
        wmma_value=context["value"],
        wmma_weight=f"({_pointer(weight)} + ({_native_gguf_row_start(weight['abi'], '0', 'Q4_0X8 WMMA')}))",
        wmma_result=f"({_pointer(result)} + ({output_domain['owner_base_offset']}))",
    )
