# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Keep completed route rounding at the result store, never before owner sums."""

from dataclasses import replace

import pytest
import torch

from flagmega import ir as fm
from flagmega.errors import IRSchemaError
from flagmega.evaluator import DictWeightResolver, TorchEvaluator
from flagmega.ir.ops.nn.moe.sparse_experts_combine import SparseExpertsWeightedSum


def graph(lanes, distributed, *, partial=False, round_weighted=False):
    width = 128
    scalar = fm.DType.FLOAT32
    dtype = fm.vector_type(scalar, lanes) if lanes else scalar
    result_dtype = fm.vector_type("bfloat16", lanes) if lanes else fm.DType.BFLOAT16
    lane_count = dtype.lane_count if lanes else 1
    values = fm.tensor_type(dtype, (2, 5, width // lane_count))
    coefficients = fm.tensor_type("float32", (2, 5))
    b = fm.SBP.broadcast()
    placement = fm.Placement((2, 2), "yx", "bb")
    if distributed:
        values = fm.DistributedType(values, (b, fm.SBP.split_block_cyclic(
            (0, ), 2) if partial else b, fm.SBP.split_contiguous((1, ))), placement)
        coefficients = fm.DistributedType(coefficients, values.axis_policies[:2], placement)

    class Graph(fm.Module):

        def forward(self):
            v = self.input("projections", values, id="projections")
            c = self.input("coefficients", coefficients, id="coefficients")
            y = fm.F.nn.sparse_experts_combine(v, c, output_dtype=result_dtype, round_weighted_output=round_weighted,
                                               name="combined")
            self.function("main", (v, c), (y, ))

    return Graph(dialect="tir", stage="distributed_tir", entry="main").build()


def test_legacy_weighted_sum_keeps_fp32_default():
    module = graph((2, 4), False)
    node = module.node_map["combined"]
    call = SparseExpertsWeightedSum.prepare(tuple(module.node_map[key] for key in node.inputs), node.attrs)
    assert call.result_type.dtype == fm.vector_type("float32", (2, 4))


def test_complete_combine_cost_has_no_separate_cast_materialization():
    from flagmega.ir.ops.nn.moe.sparse_experts_combine import SparseExpertsCombine

    module = graph((8, ), False)
    node = module.node_map["combined"]
    inputs = tuple(module.node_map[key] for key in node.inputs)
    factors = SparseExpertsCombine.cost_factors(inputs, node.attrs, node.type)
    assert factors.block_local_memory_load_bytes == 2 * 5 * 128 * 4 + 2 * 5 * 4
    assert factors.block_local_memory_store_bytes == 2 * 128 * 2
