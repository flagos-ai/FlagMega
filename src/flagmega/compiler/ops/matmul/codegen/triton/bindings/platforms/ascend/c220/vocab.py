# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Bind the Ascend packed Q4_0 vocabulary GEMV and its FP8 activation preparation."""

from flagmega.compiler.core.codegen.triton.layout.operand_bindings import _buffer, _pointer, _static_shape
from flagmega.errors import CodegenError


def bind_q4_vocab_schedule(implementation, rule, tokens, parameters):
    if not tokens.is_fixed or tokens.fixed_value != 1:
        return None
    tile = rule.candidate.tile_n
    return implementation, None, {
        **parameters,
        "kernel_scheme": "ascend_q4_vocab",
        "vocab_tile": tile,
        "vocab_block_tile": rule.candidate.tile_k // 32,
        "compute_num_warps": rule.candidate.num_warps,
    }


def encode_q4_vocab(raw, source, result, width, k):
    codes = _buffer(raw, "inputs", "rhs")
    prepared = _buffer(raw, "workspaces", "prepared_value")
    row_bytes = k // 32 * 18
    if (
        _static_shape(source["abi"], "local_capacity_shape") != (1, k)
        or _static_shape(result["abi"], "local_capacity_shape") != (1, width)
        or source["abi"]["scalar_storage_strides"][-1] != 1
        or result["abi"]["scalar_storage_strides"][-1] != 1
        or tuple(codes["abi"]["scalar_storage_strides"]) != (row_bytes, 1)
    ):
        raise CodegenError("Ascend packed Q4_0 vocabulary GEMV requires complete contiguous rows.")
    params = raw["parameters"]
    tile = params["vocab_tile"]
    cores = min(int(params["vector_cores"]), -(-width // tile))
    warps = params["compute_num_warps"]
    return {
        "width": width, "k": k, "tile": tile, "block_tile": params["vocab_block_tile"], "cores": cores,
        "source_ptr": _pointer(source), "weight_ptr": _pointer(codes),
        "prepared_ptr": _pointer(prepared), "output_ptr": _pointer(result),
        "native_phases": (
            ("prepare", (k // 32, 1, 1), warps, None),
            ("gemv", (cores, 1, 1), warps, None),
        ),
    }
