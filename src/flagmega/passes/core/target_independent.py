# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Canonicalize primitive operations before layout planning."""

from flagmega.ir import IRModule, verify_module
from flagmega.passes.core.rewriter import DataflowPass
from flagmega.rules.neutral.algebraic.fold_cast import fold_cast_rule
from flagmega.rules.neutral.algebraic.fold_matmul_cast import fold_matmul_cast_rule
from flagmega.rules.neutral.algebraic.fold_singleton_gather import fold_singleton_gather_rule
from flagmega.rules.neutral.algebraic.lower_fused_region import expand_fused_region_rule


def decompose_complex_ops(module: IRModule) -> IRModule:
    return DataflowPass("FoldOutputConversions", (
        expand_fused_region_rule(), fold_cast_rule(), fold_singleton_gather_rule(), fold_matmul_cast_rule(),
    )).run(verify_module(module))
