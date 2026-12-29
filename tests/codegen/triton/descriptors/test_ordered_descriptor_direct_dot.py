# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Explicit direct dot-operand shared loads preserve the packed address contract."""
from copy import deepcopy
import pytest
from flagmega.compiler.core.codegen.triton import describe_tir_package, render_tir_package
from flagmega.compiler.core.codegen.triton.kernel_call_renderers import _dense_matmul_call
from flagmega.abi.package.runtime_binding import describe_function_runtime_binding
from flagmega.errors import CodegenError


def raw_call(module):
    binding = describe_function_runtime_binding(module)
    raw = deepcopy(next(v for v in binding['call_abi']['kernel_calls'] if v['family'] == 'dense_matmul'))
    raw['parameters'].update(accumulation_mode='ordered_mma', mma_block_k=128)
    return raw


def test_direct_rhs_coordinates_cover_original_slot():
    old = {(k // 16, n // 8, ((n % 8) * 16 + k % 16) // 64, ((n % 8) * 16 + k % 16) % 64)
           for n in range(16)
           for k in range(1024)}
    parts = [{(k // 16, n // 8, ((n % 8) * 16 + k % 16) // 64, ((n % 8) * 16 + k % 16) % 64)
              for k in range(start, start + 128)
              for n in range(16)}
             for start in range(0, 1024, 128)]
    assert len(old) == 16384 and all(len(x) == 2048 for x in parts)
    assert set.union(*parts) == old and sum(map(len, parts)) == len(old)
