# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Compatibility exports for the split implementation."""

from flagmega.compiler.core.codegen.triton.families.bindings.common import register_builtin_family_encoder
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


@register_builtin_family_encoder('dense_matmul')
def _dense_matmul_call(raw):
    if raw["variant"] == "sm120_contiguous":
        return contiguous_matmul_call(raw)
    return _dense_matmul_core(raw)
