# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Compatibility exports for the split implementation."""

from flagmega.compiler.core.codegen.triton.families.bindings.common import (
    _buffer,
    _pointer,
    _static_shape,
    _triton_dtype,
    register_builtin_family_encoder,
)
from flagmega.compiler.core.codegen.triton.families.bindings.matmul.dense import _dense_matmul_core
from flagmega.compiler.core.codegen.triton.families.bindings.matmul.gemv import (
    _bf16_row_vector_width as _bf16_row_vector_width,
)
from flagmega.compiler.core.codegen.triton.families.bindings.matmul.gemv import (
    _configure_dense_lhs_staging as _configure_dense_lhs_staging,
)
from flagmega.compiler.core.codegen.triton.families.bindings.matmul.gemv import (
    _dense_matmul_mma_call as _dense_matmul_mma_call,
)
from flagmega.compiler.core.codegen.triton.families.bindings.matmul.gemv import (
    _split_n_gemv_call as _split_n_gemv_call,
)
from flagmega.compiler.core.codegen.triton.families.bindings.matmul.gemv import (
    _split_wmma_call as _split_wmma_call,
)
from flagmega.compiler.core.codegen.triton.families.bindings.matmul.gemv import (
    _warp_gemv_call as _warp_gemv_call,
)
from flagmega.compiler.core.codegen.triton.families.bindings.matmul.platforms.nvidia.sm120.contiguous import (
    contiguous_matmul_call,
)
from flagmega.compiler.core.codegen.triton.families.bindings.matmul.weight_access import (
    _dense_weight_access as _dense_weight_access,
)
from flagmega.compiler.core.codegen.triton.families.bindings.matmul.weight_access import (
    _k_major_n8_k16_k_contiguity as _k_major_n8_k16_k_contiguity,
)
from flagmega.compiler.core.codegen.triton.families.bindings.matmul.weight_access import (
    _verify_k_major_n8_k16_weight as _verify_k_major_n8_k16_weight,
)
from flagmega.compiler.core.codegen.triton.layout.physical_access import emit_active_extent


@register_builtin_family_encoder('dense_matmul')
def _dense_matmul_call(raw):
    if raw["variant"] == "sm120_contiguous":
        return contiguous_matmul_call(raw)
    if raw["variant"] == "sm120_router_warp_fma":
        lhs = _buffer(raw, "inputs", "lhs")
        rhs = _buffer(raw, "inputs", "rhs")
        out = _buffer(raw, "outputs", "result")
        params = raw["parameters"]
        _, n = _static_shape(out["abi"], "local_capacity_shape")
        k = _static_shape(lhs["abi"], "local_capacity_shape")[1]
        rows = int(params["rows"])
        bk = int(params["block_k"])
        token_tile = int(params["token_tile"])
        return {
            "lhs": _pointer(lhs), "rhs": _pointer(rhs), "result": _pointer(out),
            "x_stride": lhs["abi"]["scalar_storage_strides"][0],
            "out_stride": out["abi"]["scalar_storage_strides"][0],
            "tokens": emit_active_extent(out["abi"], 0),
            "n": n, "k": k, "rows": rows, "bk": bk, "token_tile": token_tile,
            "out_dtype": _triton_dtype(str(out["abi"]["scalar_dtype"])),
        }
    if raw["variant"] == "sm120_mma":
        lhs = _buffer(raw, "inputs", "lhs")
        rhs = _buffer(raw, "inputs", "rhs")
        out = _buffer(raw, "outputs", "result")
        params = raw["parameters"]
        _, n = _static_shape(out["abi"], "local_capacity_shape")
        k = _static_shape(lhs["abi"], "local_capacity_shape")[1]
        return {
            "lhs": _pointer(lhs), "rhs": _pointer(rhs), "result": _pointer(out),
            "x_stride": lhs["abi"]["scalar_storage_strides"][0],
            "w_stride": rhs["abi"]["scalar_storage_strides"][0],
            "out_stride": out["abi"]["scalar_storage_strides"][0],
            "tokens": emit_active_extent(out["abi"], 0),
            "n": n, "k": k,
            "tile_m": int(params["tile_m"]),
            "tile_n": int(params["tile_n"]),
            "tile_k": int(params["tile_k"]),
            "num_stages": int(params.get("num_stages", 3)),
            "out_dtype": _triton_dtype(str(out["abi"]["scalar_dtype"])),
        }
    return _dense_matmul_core(raw)
