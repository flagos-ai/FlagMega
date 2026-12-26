# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""The same legal candidates react to chip-wide resources."""

from tests.compiler_host import compiler_for_target

from dataclasses import replace

import pytest

from flagmega.codegen.triton.cost_model import CostContext, Workload, score_implementation
from flagmega.codegen.triton.programs.kernel_programs import greedy_sample_phase_geometry
from flagmega.compiler import Compiler
from flagmega.targets import H800_SXM_132SM, H20_SXM_78SM, RTX_5060TI_36SM, NvidiaSm90Target
from tests.passes.test_execution_domain_generalization import _projection

TOPOLOGIES = (RTX_5060TI_36SM, H20_SXM_78SM, H800_SXM_132SM)


@pytest.mark.parametrize("topology", TOPOLOGIES)
def test_l2_residency_changes_large_projection_cost(topology):
    compiler = compiler_for_target(NvidiaSm90Target(topology=topology))
    module = compiler.compile(_projection(4352, 2304), stop_after="fuse-regions").module
    point = next(point for point in module.selection_points if point.id == "tir.projection")
    context = CostContext(module, compiler.target, module.node_map[point.owner], point.candidates)
    implementation = context.target.triton_implementation_model.implementation("tir.dense_matmul.scalar_gemv")
    work = Workload(40_000_000, 4, 0)
    actual = score_implementation(context, implementation, workload=work)
    no_reuse = replace(context, target=NvidiaSm90Target(topology=replace(topology, l2_cache_bytes=1)))
    streaming = score_implementation(no_reuse, implementation, workload=work)
    if topology is RTX_5060TI_36SM:
        assert actual == streaming
    else:
        assert actual < streaming
