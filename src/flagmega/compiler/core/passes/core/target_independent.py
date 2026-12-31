# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Canonicalize primitive operations before layout planning."""

from flagmega.compiler.core.passes.core.rewriter import DataflowPass
from flagmega.compiler.core.rewrite.algebraic.fold_cast import fold_cast_rule
from flagmega.compiler.core.rewrite.algebraic.fold_matmul_cast import fold_matmul_cast_rule
from flagmega.compiler.core.rewrite.algebraic.fold_singleton_gather import fold_singleton_gather_rule
from flagmega.compiler.core.rewrite.algebraic.lower_fused_region import expand_fused_region_rule
from flagmega.ir import IRModule, verify_module


def decompose_complex_ops(module: IRModule) -> IRModule:
    return DataflowPass("FoldOutputConversions", (
        expand_fused_region_rule(), fold_cast_rule(), fold_singleton_gather_rule(), fold_matmul_cast_rule(),
    )).run(verify_module(module))
