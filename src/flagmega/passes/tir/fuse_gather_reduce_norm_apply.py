# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Compatibility entry points for the grouped dataflow fusion rules."""

from flagmega.ir.backend import backend_for
from dataclasses import dataclass

from flagmega.ir import IRModule
from flagmega.passes.rewriter import DataflowPass
from flagmega.rules.ftt.fuse_gather_reduce_norm_apply import fuse_gather_reduce_norm_apply_rule as _ftt_fuse_gather_reduce_norm_apply_rule, _is_zero_splat as _ftt__is_zero_splat, _users as _ftt__users
from flagmega.rules.ntt.fuse_gather_reduce_norm_apply import fuse_gather_reduce_norm_apply_rule as _ntt_fuse_gather_reduce_norm_apply_rule, _is_zero_splat as _ntt__is_zero_splat, _users as _ntt__users
from flagmega.rules.ftt.fuse_gather_reduce_norm_apply import (
    fuse_gather_reduce_norm_apply_rule,
    _is_zero_splat as _is_zero_splat,
    _users as _users,
)


def fuse_gather_reduce_norm_apply(module: IRModule) -> IRModule:
    fuse_gather_reduce_norm_apply_rule = _ntt_fuse_gather_reduce_norm_apply_rule if backend_for(module) == "ntt" else _ftt_fuse_gather_reduce_norm_apply_rule
    return DataflowPass("fuse_gather_reduce_norm_apply", (fuse_gather_reduce_norm_apply_rule(),),
                        rewrite_constants=False, remove_unused=False).run(module)


@dataclass(frozen=True)
class FuseGatherReduceNormApplyPass:
    name: str = "FuseGatherReduceNormApply"
    preserves: frozenset[str] = frozenset()

    def run(self, module: IRModule) -> IRModule:
        return fuse_gather_reduce_norm_apply(module)


__all__ = [
    "FuseGatherReduceNormApplyPass",
    "fuse_gather_reduce_norm_apply",
]
