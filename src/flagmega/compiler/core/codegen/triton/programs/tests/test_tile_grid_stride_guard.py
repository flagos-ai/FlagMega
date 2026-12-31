# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""The fixed tile-grid guard rejects kernels that index work by program id."""

from __future__ import annotations

import pytest

from flagmega.compiler.core.codegen.triton.programs.program_sources import (
    _assert_tile_grid_strided,
    tile_grid_stride_offenders,
)
from flagmega.errors import CodegenError

_UNSTRIDED = '''
import triton
import triton.language as tl


@triton.jit
def bad_kernel(x):
    row = tl.program_id(0)
    tl.store(x + row, 0.0)


@triton.jit
def strided_kernel(x, rows):
    for row in tl.range(tl.program_id(0), rows, tl.num_programs(0)):
        tl.store(x + row, 0.0)
'''

_BUNDLED = '''
_FLAGMEGA_BUNDLED_KERNELS = {
    'pkg.mod.bad': """
@triton.jit
def bundled_bad(x):
    row = tl.program_id(0)
    tl.store(x + row, 0.0)
""",
}
'''


def test_unstrided_program_id_is_reported():
    assert tile_grid_stride_offenders(_UNSTRIDED) == ["bad_kernel"]


def test_bundled_kernel_sources_are_checked():
    assert tile_grid_stride_offenders(_BUNDLED) == ["bad.bundled_bad"]


def test_strided_kernels_are_accepted():
    assert tile_grid_stride_offenders(_UNSTRIDED.replace("bad_kernel", "renamed")) == ["renamed"]
    strided_only = _UNSTRIDED.split("@triton.jit\ndef strided_kernel")[1]
    assert tile_grid_stride_offenders("import triton\n@triton.jit\ndef strided_kernel" + strided_only) == []


def test_guard_raises_codegen_error():
    with pytest.raises(CodegenError, match="bad_kernel"):
        _assert_tile_grid_strided(_UNSTRIDED, program="flagmega_main")
