# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from flagmega import ir as fm
from flagmega.compiler.targets import NvidiaSm120Target
from tests.compiler_host import compiler_for_target
from flagmega.compiler.core.passes.tir.tests.bufferize.test_program_lifetimes import repeated_private_frame_graph


def test_serial_non_loop_call_reuses_scratch_pool_on_ftt():
    compiler = compiler_for_target(NvidiaSm120Target())
    module = compiler.compile(repeated_private_frame_graph()).module
    plan = fm.verify_buffer_plan(module)
    physical = {buffer.id: buffer for buffer in plan.physical_buffers}
    left, right = (physical[f"callframe:main:call{i}:workspace"] for i in range(2))
    assert left.nbytes > 0 and left.nbytes == right.nbytes
    assert left.live_end < right.live_start
    assert left.offset == right.offset
