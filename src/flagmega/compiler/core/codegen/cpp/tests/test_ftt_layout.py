# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

from flagmega.compiler.core.codegen.cpp.build import (
    FLAGMEGA_ABI_INCLUDE_DIR,
    FTT_INCLUDE_DIR,
    cpp_include_dirs,
    cpp_include_flags,
)
from flagmega.compiler.core.codegen.cpp.templates import CppKernelTemplateSpec, CppTemplateRegistry
from flagmega.compiler.ops import iter_op_cpp_include_dirs


def test_native_headers_belong_to_their_architecture():
    ftt = Path(FTT_INCLUDE_DIR) / "ftt"
    cpu = ftt / "arch" / "cpu"
    assert (cpu / "ukernels_neon.h").is_file()
    assert (cpu / "ukernels_i8mm.h").is_file()
    assert not (ftt / "ukernels" / "u_quant_neon.h").exists()
    assert not (ftt / "ukernels" / "u_quant_i8mm.h").exists()
    assert not (ftt / "detail" / "k3_binding_cache.h").exists()
    assert not (ftt / "arch" / "hexagon" / "map_window.h").exists()
    assert not (ftt / "kernels").exists()
    assert not (ftt / "runtime.h").exists()
    assert not (ftt / "program_abi.h").exists()
    assert (Path(FLAGMEGA_ABI_INCLUDE_DIR) / "flagmega" / "runtime.h").is_file()
    assert (Path(FLAGMEGA_ABI_INCLUDE_DIR) / "flagmega" / "program_abi.h").is_file()
    assert (ftt / "vector_traits.h").is_file()
    assert (ftt / "vector_io.h").is_file()
    assert (ftt / "vector_mma.h").is_file()
    assert (ftt / "tensor_vector.h").is_file()
    assert (cpu / "vector.h").is_file()
    assert (ftt / "arch" / "hexagon" / "vector.h").is_file()


def test_op_cpp_headers_live_under_op_domains_and_are_exposed_by_include_flags():
    op_dirs = iter_op_cpp_include_dirs()
    assert op_dirs
    include_dirs = cpp_include_dirs()
    assert include_dirs[0] == FTT_INCLUDE_DIR
    assert include_dirs[1] == FLAGMEGA_ABI_INCLUDE_DIR
    assert set(op_dirs).issubset(include_dirs)
    flags = cpp_include_flags()
    assert flags == tuple(f"-I{directory}" for directory in include_dirs)
    assert any((root / "ftt" / "ops" / "norm" / "rms_norm.h").is_file() for root in op_dirs)
    assert any((root / "ftt" / "ops" / "matmul" / "quantized_matmul_native.h").is_file() for root in op_dirs)


def test_header_call_aliases_resolve_and_include_op_headers():
    registry = CppTemplateRegistry()
    for kernel, variant, expected_header in (
        ("rms_norm", "portable", "#include <ftt/ops/norm/rms_norm.h>"),
        ("quantized_matmul", "cpu_native", "#include <ftt/ops/matmul/quantized_matmul_native.h>"),
    ):
        name = registry.resolve(CppKernelTemplateSpec(kernel, variant))
        source = registry._builtin_source(name)
        assert source is not None
        assert expected_header in source


def test_cpp_root_keeps_build_and_layout_helpers_in_subpackages():
    import flagmega.compiler.core.codegen.cpp as cpp_pkg

    cpp = Path(cpp_pkg.__file__).resolve().parent
    assert len(list(cpp.glob("*.py"))) <= 16


def test_vendor_plugins_fit_ftt_v2_header_budgets():
    arch = Path(FTT_INCLUDE_DIR) / "ftt" / "arch"
    for vendor, budget in (("hexagon", 4500), ("spacemit", 3000)):
        headers = {path.name: len(path.read_text().splitlines()) for path in (arch / vendor).glob("*.h")}
        assert headers
        assert max(headers.values()) <= 600, headers
        assert sum(headers.values()) <= budget, headers
