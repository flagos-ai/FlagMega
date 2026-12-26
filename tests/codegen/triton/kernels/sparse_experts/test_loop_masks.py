# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import ast

import pytest

from flagmega import ir as fm
from flagmega.codegen.triton import render_triton_package
from flagmega.codegen.triton.renderers.moe.sparse_common import _axis_capacity_is_active
from flagmega.compiler import Compiler
from flagmega.ir.ops.nn.moe.sparse_experts_gate_up import SparseExpertsGateUp
from flagmega.ir.ops.nn.moe.sparse_experts_down import SparseExpertsDown
from tests.codegen.triton.kernels.sparse_experts.helpers import stage_module
from tests.codegen.triton.kernels.sparse_experts.test_routes import route_module


@pytest.mark.parametrize("routes,policy,expected", [
    (9, fm.SBP.broadcast(), True),
    (4, fm.SBP.split_contiguous((0, )), True),
    (6, fm.SBP.split_contiguous((0, ), 4), False),
    (4, fm.SBP.split_contiguous((0, ), 4), False),
    (8, fm.SBP.split_block_cyclic((0, ), 2), True),
    (3, fm.SBP.split_block_cyclic((0, ), 2), False),
    (fm.dim("routes", minimum=1, maximum=9), fm.SBP.broadcast(), False),
])
def test_full_axis_proof_uses_active_extent_not_global_divisibility(routes, policy, expected):
    value_type = fm.DistributedType(fm.tensor_type("int32", (1, routes)), (fm.SBP.broadcast(), policy),
                                    fm.Placement((2, ), "x", "b"))
    capacity = fm.local_shape(value_type)[1]
    capacity = capacity.fixed_value if capacity.is_fixed else capacity.maximum
    assert _axis_capacity_is_active(value_type, 1, capacity) == expected
