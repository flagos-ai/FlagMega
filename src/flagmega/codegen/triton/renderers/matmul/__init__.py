# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from flagmega.codegen.triton.renderers.matmul.interleaved_projection import interleaved_projection_call
from flagmega.codegen.triton.renderers.matmul.partitioned_linear import partitioned_linear_call

from .matmul import (
    _dense_matmul_call,
    _dense_matmul_glu_call,
    _k_major_n8_k16_k_contiguity,
)

__all__ = [
    "_dense_matmul_call",
    "_dense_matmul_glu_call",
    "_k_major_n8_k16_k_contiguity",
    "interleaved_projection_call",
    "partitioned_linear_call",
    "split_k_dense_glu_call",
]
