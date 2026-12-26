# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from tests.compiler_host import compiler_for_target

from dataclasses import replace

from flagmega import ir as fm
from flagmega.contracts.target import ModuleProfile
from flagmega.compiler import Compiler
from flagmega.passes.core.pipeline import RewriteRegistry
from flagmega.passes import AutoVectorizePass
from flagmega.passes.vectorize.packing import FttPackingPolicy
from flagmega.passes.vectorize.rules import VectorizeNormApply, VectorizeNormStats, VectorizeQKVRoPEWithCache, VectorizeRMSNorm
from flagmega.passes.vectorize.rules.producers.block_scaled_matmul import block_scaled_matmul_producer_rule
from flagmega.passes.vectorize.rules.producers.embedding import embedding_producer_rule
from flagmega.rules.neutral.helpers.utility import make_node
from flagmega.targets import ConfiguredTarget, NvidiaSm120Target
from tests.passes.tir.bufferize.test_program_lifetimes import repeated_private_frame_graph
from tests.rules.ftt.packing.test_pack_qkv_parallel_linear import QKVModule
from tests.rules.ftt.packing.test_pack_vectorized_matmul import _module as projection_module
from tests.rules.ftt.vectorize.test_norm_apply_rule import _ApplyModule
from tests.rules.ftt.vectorize.test_norm_stats_rule import _StatsModule
from tests.rules.ftt.vectorize.test_qkv_rope_with_cache_rule import _FusedModule


def test_serial_non_loop_call_reuses_scratch_pool_on_ftt():
    compiler = compiler_for_target(NvidiaSm120Target())
    module = compiler.compile(repeated_private_frame_graph()).module
    plan = fm.verify_buffer_plan(module)
    physical = {buffer.id: buffer for buffer in plan.physical_buffers}
    left, right = (physical[f"callframe:main:call{i}:workspace"] for i in range(2))
    assert left.nbytes > 0 and left.nbytes == right.nbytes
    assert left.live_end < right.live_start
    assert left.offset == right.offset
