# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from importlib.resources import files

import pytest


@pytest.mark.parametrize("relative_path", [
    "codegen/cpp/templates/kernels/quantized/block_fp8/simt.cpp.jinja",
    "codegen/cpp/templates/kernels/quantized/matmul_glu/simt.cpp.jinja",
    "codegen/cpp/ftt/include/ftt/ftt.h",
    "codegen/cpp/ftt/include/ftt/detail/shape_ops.h",
    "codegen/cpp/ftt/THIRD-PARTY-LICENSE",
    "codegen/triton/kernels/_shared/iq4_xs_q8_1_decode.py.jinja",
])
def test_compiler_assets_are_available_from_installed_package(relative_path):
    assert files("flagmega").joinpath(*relative_path.split("/")).is_file()
