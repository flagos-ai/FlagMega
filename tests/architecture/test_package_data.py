# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from importlib.resources import files

import pytest


@pytest.mark.parametrize("relative_path", [
    "compiler/ops/tensor/codegen/cpp/templates/kernels/concat/portable.cpp.jinja",
    "compiler/ops/matmul/codegen/cpp/templates/kernels/dense_matmul/packed_accumulation.cpp.jinja",
    "compiler/core/codegen/cpp/ftt/include/ftt/ftt.h",
    "compiler/core/codegen/cpp/ftt/include/ftt/detail/shape_ops.h",
    "compiler/core/codegen/cpp/ftt/THIRD-PARTY-LICENSE",
    "compiler/ops/moe/codegen/triton/templates/_synthesized/moe.py.jinja",
    "compiler/ops/norm/codegen/catalog.toml",
    "compiler/ops/fused/codegen/catalog.toml",
    "compiler/ops/fused/codegen/platforms/nvidia/sm120.toml",
    "compiler/ops/quantized/codegen/platforms/nvidia/sm120.toml",
])
def test_compiler_assets_are_available_from_installed_package(relative_path):
    assert files("flagmega").joinpath(*relative_path.split("/")).is_file()
