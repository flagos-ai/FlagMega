# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace
from itertools import product

import pytest
import torch

from flagmega import ir as fm
from flagmega.errors import IRSchemaError
from flagmega.evaluator import DictWeightResolver, TorchEvaluator
from flagmega.ir.ops.nn.moe.sparse_experts_combine import SparseExpertsCombine, SparseExpertsWeightedSum
from flagmega.passes.core.target_independent import decompose_complex_ops
from tests.codegen.triton.kernels.sparse_experts.helpers import build_module, operands, values_for


def combine_types(*, partial=True):
    b = fm.SBP.broadcast()
    route = fm.SBP.split_block_cyclic((0, ), 2)
    hidden = fm.SBP.split_contiguous((2, ))
    mesh = fm.Placement((2, 2, 2), "xyz", "bbb")
    return {
        "projections":
        fm.DistributedType(fm.tensor_type("float32", (2, 5, 32)), (b, route, hidden), mesh,
                           fm.SBP.partial((1, )) if partial else None),
        "router_expert_weights":
        fm.DistributedType(fm.tensor_type("float32", (2, 5)), (b, route), mesh),
    }


def test_weighted_rounding_rejects_partial_k_but_allows_route_sharding():
    with pytest.raises(IRSchemaError, match="materialized"):
        SparseExpertsCombine.prepare(operands(SparseExpertsCombine, combine_types()), {"round_weighted_output": True})
    inputs = operands(SparseExpertsCombine, combine_types(partial=False))
    local = SparseExpertsWeightedSum.prepare(inputs, {"output_dtype": "bfloat16", "round_weighted_output": True})
    assert local.result_type.partial == fm.SBP.partial((0, ))
