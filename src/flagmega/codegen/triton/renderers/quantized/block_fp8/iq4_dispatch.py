# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Triton iq4 dispatch."""

from __future__ import annotations

from flagmega.codegen.triton.programs.kernel_programs import iq4_v2_geometry_supported
from flagmega.codegen.triton.renderers.common import _buffer, _pointer
from flagmega.codegen.triton.renderers.distributed.boxing import _canonical_writer_active
from flagmega.errors import CodegenError


def _iq4_dp4a_context(raw, context, value_abi, weight_abi, n, k, rows, *, gated=False):
    parameters = raw["parameters"]
    tile = parameters.get("dp4a_tile_n")
    v2 = parameters.get("iq4_xs_dp4a_v2", False)
    warps = parameters.get("dp4a_warps")
    valid_geometry = iq4_v2_geometry_supported(tile, warps, gated=gated) and k == 4096 if v2 else tile in (1, 2, 4)
    if (
        context["weight_encoding"] != "IQ4_XS"
        or context["activation_quantization"] != "ggml_q8_1_fp32"
        or rows != 1
        or not 0 < k <= 4096
        or k % 256
        or not valid_geometry
        or n % tile
        or tuple(weight_abi["scalar_storage_strides"]) != (k // 256 * 136, 1)
    ):
        raise CodegenError("IQ4_XS DP4A requires one FP32 Q8_1 activation row and complete row tasks.")
    aligned_words = weight_abi["alignment_bytes"] >= 4 and weight_abi["pool_byte_offset"] % 4 == 0
    result = {"iq4_xs_dp4a": True, "dp4a_tile_n": tile, "iq4_aligned_words": aligned_words}
    if v2:
        if tuple(value_abi["scalar_storage_strides"])[-1] != 1 or context["local_n_capacity"] != n:
            raise CodegenError("Warp IQ4_XS DP4A requires contiguous activations and the full output width.")
        aligned_u64 = weight_abi["alignment_bytes"] >= 8 and weight_abi["pool_byte_offset"] % 8 == 0
        cache = parameters.get("iq4_weight_cache", ".nc")
        if cache not in ("", ".cs", ".nc"):
            raise CodegenError("Unsupported IQ4_XS weight cache modifier.")
        magic_float = parameters.get("iq4_magic_float", False)
        if type(magic_float) is not bool or (magic_float and not gated):
            raise CodegenError("IQ4_XS magic-float decode requires a gated row task.")
        iq4_int8_dp4a = parameters.get("iq4_int8_dp4a", False)
        iq4_exact_div = parameters.get("iq4_exact_div", False)
        iq4_round_to_even = parameters.get("iq4_round_to_even", False)
        if any(type(flag) is not bool for flag in (iq4_int8_dp4a, iq4_exact_div, iq4_round_to_even)):
            raise CodegenError("IQ4_XS integer dot, exact division and rounding flags must be boolean.")
        if iq4_int8_dp4a and (warps > tile or magic_float):
            raise CodegenError("IQ4_XS integer dot requires whole-row tasks without magic-float decode.")
        result.update(
            iq4_xs_dp4a_v2=True,
            dp4a_warps=warps,
            iq4_weight_cache=cache,
            iq4_magic_float=magic_float,
            iq4_int8_dp4a=iq4_int8_dp4a,
            iq4_exact_div=iq4_exact_div,
            iq4_round_to_even=iq4_round_to_even,
            iq4_weight_alignment=8 if aligned_u64 else 4 if aligned_words else 1,
            iq4_wide_source=value_abi["alignment_bytes"] >= 16 and value_abi["pool_byte_offset"] % 16 == 0,
        )
    return result


def _gated_block_fp8_call(raw):
    from flagmega.codegen.triton.renderers.common import dense_row_abi

    value, weight, scale, gate = (_buffer(raw, "inputs", name) for name in ("value", "weight", "weight_scale", "gate"))
    result = _buffer(raw, "outputs", "result")
    rows, k = dense_row_abi(value["abi"], "float32")
    n, row_bytes = dense_row_abi(weight["abi"], "uint8")
    from flagmega.ir.formats.quantized import BLOCK_BYTES, block_elements

    encoding = raw["semantic_attrs"].get("weight_encoding")
    quantization = raw["semantic_attrs"].get("activation_quantization")
    if (encoding, quantization) not in {("IQ4_XS", "ggml_q8_1_fp32"), ("Q4_0", "none"), ("Q8_0", "none")}:
        raise CodegenError("Unsupported gated native weight/activation encoding.")
    elements = block_elements(encoding)
    if (
        k % elements
        or row_bytes != k // elements * BLOCK_BYTES[encoding]
        or dense_row_abi(scale["abi"], "float32") != (n, k // elements)
        or dense_row_abi(gate["abi"], "float32") != (rows, 4)
        or dense_row_abi(result["abi"], "float32") != (rows, 4 * n)
    ):
        raise CodegenError("Invalid gated native row or gate ABI.")
    context = {
        "value": _pointer(value),
        "weight": _pointer(weight),
        "gate": _pointer(gate),
        "result": _pointer(result),
        "k": k,
        "local_m": rows,
        "local_n_capacity": n,
        "logical_n": n,
        "n_gates": 4,
        "row_bytes": row_bytes,
        "tile_n": int(raw["parameters"]["tile_n"]),
        "weight_encoding": raw["semantic_attrs"].get("weight_encoding"),
        "activation_quantization": raw["semantic_attrs"].get("activation_quantization"),
        "writer_active": _canonical_writer_active(result["abi"]),
    }
    if raw["parameters"].get("iq4_xs_dp4a"):
        context.update(_iq4_dp4a_context(raw, context, value["abi"], weight["abi"], n, k, rows, gated=True))
    return context


def _iq4_row_task_context(raw, context, weight_abi, n, k, rows):
    from flagmega.codegen.triton.programs.kernel_programs import iq4_schedule_supports_k

    tile = raw["parameters"].get("dp4a_tile_n")
    if (
        context["weight_encoding"] != "IQ4_XS"
        or context["activation_quantization"] != "ggml_q8_1_fp32"
        or rows != 1
        or tile < 1
        or n % tile
        or not iq4_schedule_supports_k(raw["parameters"], k)
        or tuple(weight_abi["scalar_storage_strides"]) != (k // 256 * 136, 1)
    ):
        raise CodegenError("IQ4_XS DP4A requires one FP32 Q8_1 activation row and complete row tasks.")
    return _iq4_schedule_context(raw["parameters"])


def _iq4_schedule_context(parameters):
    return {
        "iq4_xs_dp4a": True,
        "dp4a_tile_n": parameters["dp4a_tile_n"],
        "dp4a_warps": parameters.get("dp4a_warps", 4),
        "iq4_schedule": parameters.get("iq4_schedule", "v3"),
        "iq4_exact_div": parameters.get("iq4_exact_div", True),
    }


def _iq4_projection_alignment(value_abi, weight_abi):
    def aligned(abi, width):
        return (
            abi["alignment_bytes"] >= width and abi["pool_byte_offset"] % width == 0 and "view_byte_offset" not in abi
        )

    return {
        "iq4_weight_alignment": next((width for width in (16, 8, 4) if aligned(weight_abi, width)), 1),
        "iq4_wide_source": aligned(value_abi, 16),
    }
