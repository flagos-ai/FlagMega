# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace
import platform
import pytest
from flagmega import ir as fm
from flagmega.artifacts import write_artifact
from flagmega.compiler.core.codegen.cpp import toolchain_available
from flagmega.compiler import Compiler
from flagmega.compiler.core.options import CompileOptions
from flagmega.compiler.core.passes.tir.bufferize import FttBufferizationPolicy
from flagmega.compiler.targets.cpu.aarch64.target import CpuAarch64Target
from tests.compiler_host import compiler_for_target

torch = pytest.importorskip("torch")
TARGET = "cpu-aarch64"
pytestmark = pytest.mark.skipif(
    platform.machine().lower() not in {"arm64", "aarch64"}
    or not toolchain_available(TARGET),
    reason="An AArch64 CPU C++ toolchain is required",
)


def _compile(module, *, block_local=True, execution_policy="emulated-grid/v1", worker_count=None):
    # The emulated grid is the reference the worker policy is compared against.
    options = CompileOptions(
        target=TARGET,
        codegen_backend="cpp",
        execution_policy=execution_policy,
        worker_count=worker_count,
    )
    if not block_local:
        target = CpuAarch64Target()
        buf_options = replace(target.machine.bufferization_options(), block_local=None)
        compiler = compiler_for_target(CpuAarch64Target(
            bufferization_policy=FttBufferizationPolicy(buf_options),
            execution_policy=execution_policy or "emulated-grid/v1",
            worker_count=worker_count,
        ), options)
    else:
        compiler = Compiler(options)
    return compiler.compile(module).module


def _write(module, path, checkpoint=None):
    return write_artifact(
        module,
        path,
        target=TARGET,
        checkpoint=checkpoint,
        emit_executable=True,
        codegen_backend="cpp",
    )


def _add_module():
    class Graph(fm.Module):
        def __init__(self):
            super().__init__(dialect="high_level", stage="imported", entry="main")

        def forward(self):
            kind = fm.tensor_type("bfloat16", (3, 17))
            lhs = self.input("lhs", kind, id="lhs")
            rhs = self.input("rhs", kind, id="rhs")
            output = fm.F.math.add(lhs, rhs, name="output")
            self.function("main", (lhs, rhs), (output,))

    return Graph().build()
