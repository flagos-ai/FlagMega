# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""C++ (FTT) codegen backend for FlagMega artifacts.

Selecting this backend produces a generated ``generated_kernels.cpp`` built
against the FTT header library under ``src/ftt/include``, compiled to one shared
library and launched through the plain-C ABI in ``<flagmega/runtime.h>``. The
Triton backend under ``codegen/triton`` remains the default; this is the
alternative emission of the same selected, bufferized TIR.
"""

from flagmega.compiler.core.codegen.cpp.build import (
    FLAGMEGA_ABI_INCLUDE_DIR,
    FTT_INCLUDE_DIR,
    FTT_ROOT,
    CppToolchain,
    build_cpp_package,
    cpp_include_dirs,
    cpp_include_flags,
    resolve_toolchain,
    toolchain_available,
)
from flagmega.compiler.core.codegen.cpp.expressions import cpp_scalar_type, translate
from flagmega.compiler.core.codegen.cpp.package import render_cpp_package_artifact
from flagmega.compiler.core.codegen.cpp.renderer import (
    CPP_PACKAGE_DESCRIPTOR_SCHEMA,
    CPP_RENDERER_VERSION,
    CppCodegenConfig,
    describe_cpp_package,
    render_cpp_package,
    render_cpp_source_package,
)
from flagmega.compiler.core.codegen.cpp.templates import (
    CppKernelTemplateSpec,
    CppTemplateRegistry,
)

__all__ = [
    "CPP_PACKAGE_DESCRIPTOR_SCHEMA",
    "CPP_RENDERER_VERSION",
    "CppCodegenConfig",
    "CppKernelTemplateSpec",
    "CppTemplateRegistry",
    "CppToolchain",
    "FLAGMEGA_ABI_INCLUDE_DIR",
    "FTT_INCLUDE_DIR",
    "FTT_ROOT",
    "build_cpp_package",
    "cpp_include_dirs",
    "cpp_include_flags",
    "cpp_scalar_type",
    "describe_cpp_package",
    "render_cpp_package",
    "render_cpp_package_artifact",
    "render_cpp_source_package",
    "resolve_toolchain",
    "toolchain_available",
    "translate",
]
