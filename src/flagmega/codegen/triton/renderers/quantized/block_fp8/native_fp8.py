# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Triton native fp8."""

from __future__ import annotations

from math import prod

from flagmega.codegen.triton.layout.physical_access import emit_local_scalar_offset
from flagmega.codegen.triton.renderers.common import _buffer, _pointer, _static_shape
from flagmega.codegen.triton.renderers.quantized.block_fp8.iq4_dispatch import (
    _iq4_dp4a_context,
    _iq4_projection_alignment,
    _iq4_row_task_context,
)
from flagmega.codegen.triton.renderers.quantized.block_fp8.weight_only import _configure_amd_q4_0x8_wmma
from flagmega.errors import CodegenError


def _configure_native_block_fp8(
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
):
    if raw.get("variant") == "cooperative_wgmma":
        from flagmega.codegen.triton.renderers.quantized.block_fp8.cooperative import cooperative_block_context

        return cooperative_block_context(
            raw, context, {"value": value, "weight": weight, "weight_scale": scale}, result
        )
    if raw["parameters"].get("iq4_schedule"):
        context.update(_iq4_row_task_context(raw, context, weight["abi"], global_n_size, global_k_size, local_m))
        if context["dp4a_tile_n"] >= 1:
            if (
                value_abi["scalar_dtype"] != "float32"
                or result_abi["scalar_dtype"] != "float32"
                or value_domain["capacity"] != global_k_size
                or output_domain["capacity"] != global_n_size
                or tuple(value_abi["scalar_storage_strides"])[-1] != 1
                or tuple(result_abi["scalar_storage_strides"])[-1] != prod(lanes)
            ):
                raise CodegenError("IQ4_XS row tasks require dense FP32 activation and output rows.")
            context.update(_iq4_projection_alignment(value_abi, weight["abi"]))
    elif raw["parameters"].get("iq4_xs_dp4a"):
        context.update(_iq4_dp4a_context(raw, context, value_abi, weight["abi"], global_n_size, global_k_size, local_m))
    if raw["parameters"].get("amd_q4_0x8_wmma"):
        _configure_amd_q4_0x8_wmma(
            raw, context, weight, value_abi, result_abi, result, encoding,
            global_k_size, global_n_size, local_m, lanes, value_domain, output_domain,
        )
    if raw["parameters"].get("amd_q4_k_dp4a") or raw["parameters"].get("amd_q6_k_dp4a"):
        context["amd_q4_k_dp4a"] = bool(raw["parameters"].get("amd_q4_k_dp4a"))
        context["amd_q6_k_dp4a"] = bool(raw["parameters"].get("amd_q6_k_dp4a"))
        context["dp4a_tile_n"] = raw["parameters"]["dp4a_tile_n"]
    if raw["parameters"].get("q6_k_dp4a"):
        if (
            encoding != "Q6_K"
            or context["activation_quantization"] != "ggml_q8_1"
            or local_m != 1
            or global_k_size % 512
            or tuple(weight["abi"]["scalar_storage_strides"]) != (row_bytes, 1)
        ):
            raise CodegenError("Q6_K DP4A requires one Q8_1 activation row and dense pairs of K256 blocks.")
        if prequantized:
            context.update(
                q6_k_dp4a_prequantized=True,
                active_n=f"({context['active_n']}) * {prod(lanes)}",
                q6_k_swiglu_up_offset=(
                    global_n_size * row_bytes if raw["semantic_attrs"].get("paired_swiglu") else 0
                ),
                k=global_k_size,
                weight_base_offset=emit_local_scalar_offset(weight["abi"], ("0", "0")),
                destination_base_offset=output_domain["owner_base_offset"],
            )
        else:
            context["q6_k_dp4a"] = True
        weight_abi = weight["abi"]
        context["q6_k_aligned_words"] = weight_abi["alignment_bytes"] >= 4 and weight_abi["pool_byte_offset"] % 4 == 0
    if raw["parameters"].get("q5_k_dp4a"):
        weight_abi = weight["abi"]
        tile = raw["parameters"].get("dp4a_tile_n")
        if (
            encoding != "Q5_K"
            or context["activation_quantization"] != "ggml_q8_1_ds4"
            or local_m != 1
            or global_k_size % 256
            or tile not in (4, 8)
            or tuple(weight_abi["scalar_storage_strides"]) != (row_bytes, 1)
        ):
            raise CodegenError("Q5_K DP4A requires one DS4 activation row and dense K256 blocks.")
        context.update(
            q5_k_dp4a=True,
            dp4a_tile_n=tile,
            q5_k_aligned_words=(weight_abi["alignment_bytes"] >= 4 and weight_abi["pool_byte_offset"] % 4 == 0),
        )
    q5_v4 = raw["parameters"].get("q5_k_dp4a_v4")
    if q5_v4 or raw["parameters"].get("q5_k_dp4a_v3"):
        weight_abi = weight["abi"]
        from flagmega.codegen.triton.programs.kernel_programs import q5_v4_geometry_supports_k

        supported_k = (
            q5_v4_geometry_supports_k(raw["parameters"], global_k_size) if q5_v4 else global_k_size in (512, 2048)
        )
        if (
            encoding != "Q5_K"
            or context["activation_quantization"] != "ggml_q8_1_ds4"
            or local_m != 1
            or not supported_k
            or tuple(weight_abi["scalar_storage_strides"]) != (row_bytes, 1)
        ):
            raise CodegenError(
                "Direct Q5_K DP4A requires one DS4 activation row and dense weights with supported K geometry."
            )
        context.update(
            dp4a_tile_n=raw["parameters"]["dp4a_tile_n"],
            dp4a_warps=raw["parameters"]["dp4a_warps"],
            q5_k_aligned_vectors=weight_abi["alignment_bytes"] >= 16 and weight_abi["pool_byte_offset"] % 16 == 0,
        )
        if q5_v4:
            context.update(
                q5_k_dp4a_v4=True,
                q5_v4_cache=raw["parameters"].get("dp4a_cache", ""),
                q5_v4_header=raw["parameters"].get("dp4a_vector_header", True),
                q5_v4_prefetch=raw["parameters"].get("dp4a_prefetch", "none"),
                q5_v4_pipeline=raw["parameters"].get("dp4a_pipeline", False),
                q5_vector_source=(
                    value_abi["scalar_dtype"] == "float32"
                    and value_abi["alignment_bytes"] >= 16
                    and value_abi["pool_byte_offset"] % 16 == 0
                ),
            )
        else:
            context["q5_k_dp4a_v3"] = True
    if raw["parameters"].get("q5_k_dp4a_v2"):
        tile = raw["parameters"].get("dp4a_tile_n")
        warps = raw["parameters"].get("dp4a_warps")
        weight_abi = weight["abi"]
        if (
            encoding != "Q5_K"
            or context["activation_quantization"] != "ggml_q8_1_ds4"
            or local_m != 1
            or global_k_size <= 0
            or global_k_size % 512
            or tuple(weight_abi["scalar_storage_strides"]) != (row_bytes, 1)
        ):
            raise CodegenError("Warp Q5_K DP4A requires one DS4 activation row and dense K512 pairs.")
        context.update(
            q5_k_dp4a_v2=True,
            dp4a_tile_n=tile,
            dp4a_warps=warps,
            q5_k_aligned_words=(weight_abi["alignment_bytes"] >= 4 and weight_abi["pool_byte_offset"] % 4 == 0),
        )

    return context


def _configure_planar_vocab(raw, parameters, context, global_n_size, result_abi, output_domain):
    if parameters.get("wide_schedule") == "vocab" and parameters.get("planar_q4_0"):
        layout = raw["parameters"].get("planar_q4_0_layout")
        if context.get("wide_schedule") != "vocab" or layout not in {
            "matrix",
            "row",
            "tiled_transposed",
            "tiled_transposed_f16_codes",
        }:
            raise CodegenError("Planar Q4_0 requires a dense, complete Ascend GEMV weight ABI.")
        if layout.startswith("tiled_transposed") and output_domain["capacity"] % context["tile_n"]:
            raise CodegenError("Tile-transposed Q4_0 requires complete output tiles.")
        context.update(planar_q4_0_layout=layout, planar_q4_0_tile_k=raw["parameters"]["tile_k"])
        tail_n = raw["parameters"].get("planar_q4_0_tail_n", 0)
        if type(tail_n) is not int or (
            tail_n
            and (
                layout != "tiled_transposed"
                or tail_n < 32
                or tail_n >= context["tile_n"]
                or tail_n & (tail_n - 1)
                or context["tile_n"] % tail_n
            )
        ):
            raise CodegenError("Planar Q4_0 tail slices must evenly subdivide a transposed output tile.")
        context["planar_q4_0_tail_n"] = tail_n
        if parameters.get("planar_q4_0_split_k"):
            from flagmega.codegen.triton.implementation import ascend_split_k_vocab_geometry

            tile = context["tile_n"]
            cores = parameters["ascend_vector_cores"]
            k = context["k"]
            if (
                layout != "tiled_transposed_f16_codes"
                or result_abi["scalar_dtype"] != "float32"
                or k < 256
                or k & (k - 1)
                or global_n_size // tile < cores
            ):
                raise CodegenError("Split-K Ascend GEMV requires whole output tiles and power-of-two K.")
            full, tail, splits = ascend_split_k_vocab_geometry(global_n_size, k, tile, cores)
            coeff = _buffer(raw, "workspaces", "activation_coefficients")
            if _static_shape(coeff["abi"], "logical_shape") != (k + k // 32,):
                raise CodegenError("Split-K Ascend GEMV has an incompatible coefficient workspace.")
            partials = "None"
            if tail:
                scratch = _buffer(raw, "workspaces", "tail_partials")
                shape = _static_shape(scratch["abi"], "logical_shape")
                if shape != (tail, splits, tile):
                    raise CodegenError(f"Split-K Ascend GEMV requires partials {(tail, splits, tile)}, got {shape}.")
                partials = _pointer(scratch)
            context["ascend_split_k_vocab"] = {
                "coefficients": _pointer(coeff),
                "partials": partials,
                "cores": cores,
                "full": full,
                "tail": tail,
                "splits": splits,
            }
            context["ascend_vocab_phase"] = "gemv"
