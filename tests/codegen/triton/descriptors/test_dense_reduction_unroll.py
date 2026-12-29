# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Dense GEMV must consume the unroll contract its renderer already validates."""

from copy import deepcopy
import pytest

from flagmega.compiler.core.codegen.triton import describe_tir_package, render_tir_package
from flagmega.compiler.core.codegen.triton.kernel_call_renderers import _dense_matmul_call
from flagmega.abi.package.runtime_binding import describe_function_runtime_binding
from flagmega.errors import CodegenError
