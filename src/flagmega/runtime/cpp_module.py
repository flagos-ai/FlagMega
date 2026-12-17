# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Compatibility exports for the generated C++ call-graph runtime."""

from flagmega.runtime.backends.cpp_library import _CppPackageLibrary as _CppPackageLibrary
from flagmega.runtime.backends.cpp_runtime import (
    CppCallGraphRuntime as GeneratedCppTirCallGraphModule,
    _cpp_program_stream as _cpp_program_stream,
    _device_pointer as _device_pointer,
    create_cpp_tir_runtime as create_cpp_tir_runtime,
)

__all__ = ["GeneratedCppTirCallGraphModule", "create_cpp_tir_runtime"]
