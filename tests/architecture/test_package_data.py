# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from importlib.resources import files

import pytest


@pytest.mark.parametrize("relative_path", [
    "abi/native/include/flagmega/runtime.h",
    "abi/native/include/flagmega/program_abi.h",
    "compiler/ops/tensor/codegen/cpp/templates/kernels/concat/portable.cpp.jinja",
    "compiler/ops/matmul/codegen/cpp/templates/kernels/dense_matmul/packed_accumulation.cpp.jinja",
    "compiler/ops/norm/codegen/cpp/include/ftt/ops/norm/rms_norm.h",
    "compiler/ops/matmul/codegen/cpp/include/ftt/ops/matmul/quantized_matmul_native.h",
    "compiler/ops/moe/codegen/triton/templates/_synthesized/moe.py.jinja",
    "compiler/ops/norm/codegen/catalog.toml",
    "compiler/ops/fused/codegen/catalog.toml",
    "compiler/ops/fused/codegen/platforms/nvidia/sm120.toml",
    "compiler/ops/matmul/codegen/platforms/nvidia/sm120.toml",
    "compiler/ops/tensor/codegen/platforms/nvidia/sm120.toml",
])
def test_compiler_assets_are_available_from_installed_package(relative_path):
    assert files("flagmega").joinpath(*relative_path.split("/")).is_file()


def test_ftt_headers_are_resolvable():
    from flagmega.compiler.core.codegen.cpp.build import FLAGMEGA_ABI_INCLUDE_DIR, FTT_INCLUDE_DIR, FTT_ROOT

    assert (FTT_INCLUDE_DIR / "ftt" / "ftt.h").is_file()
    assert (FTT_INCLUDE_DIR / "ftt" / "detail" / "shape_ops.h").is_file()
    assert (FTT_ROOT / "THIRD-PARTY-LICENSE").is_file()
    assert (FLAGMEGA_ABI_INCLUDE_DIR / "flagmega" / "runtime.h").is_file()
    assert (FLAGMEGA_ABI_INCLUDE_DIR / "flagmega" / "program_abi.h").is_file()
