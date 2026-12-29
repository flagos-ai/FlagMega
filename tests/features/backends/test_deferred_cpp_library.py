# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Feature regression: deferred C++ library build (--no-cpp-build-library)."""

import pytest

from flagmega.compiler.core.codegen.cpp.backend import CppCodegenBackend
from flagmega.errors import CodegenError


@pytest.mark.parametrize("target", ["hexagon-v73", "hexagon-v81"])
def test_hexagon_allows_deferred_cpp_library_build(target):
    backend = CppCodegenBackend()
    backend.validate_options({"cpp_build_library": False}, target=target, emit_executable=True)
    sections = backend.required_sections({"target": target, "codegen": {"library": None}})
    assert sections == {"codegen.source": backend.source_section_kind}


@pytest.mark.parametrize(
    "target",
    ["nvidia-sm120", "amd-gfx1151", "cpu-aarch64", "spacemit-k3", "espressif-esp32p4"],
)
def test_non_hexagon_targets_require_built_cpp_library(target):
    backend = CppCodegenBackend()
    with pytest.raises(CodegenError, match="requires a built library"):
        backend.validate_options({"cpp_build_library": False}, target=target, emit_executable=True)
    sections = backend.required_sections({"target": target, "codegen": {"library": None}})
    assert "codegen.library" in sections
