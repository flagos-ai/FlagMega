# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Scoped SM90 candidates for explicit two-program GU semantics."""
from flagmega.ir.backend import backend_for
from flagmega.ir.ops.ftt.split_k_dense_glu import SplitKDenseGluProjection as _ftt_SplitKDenseGluProjection, SplitKDenseGluEpilogue as _ftt_SplitKDenseGluEpilogue
from flagmega.ir.ops.ntt.split_k_dense_glu import SplitKDenseGluProjection as _ntt_SplitKDenseGluProjection, SplitKDenseGluEpilogue as _ntt_SplitKDenseGluEpilogue
from flagmega.ir.ops.ftt.split_k_dense_glu import SplitKDenseGluProjection, SplitKDenseGluEpilogue
from .core import TritonCandidateProposal


class SplitKDenseGluCandidateProvider:
    op_names = frozenset((SplitKDenseGluProjection.op_name, SplitKDenseGluEpilogue.op_name))

    def propose(self, node, context):
        SplitKDenseGluProjection = _ntt_SplitKDenseGluProjection if backend_for(context.module, node) == "ntt" else _ftt_SplitKDenseGluProjection
        if (getattr(context.target, 'codegen_platform', None) != 'nvidia'
                or getattr(context.target, 'codegen_architecture', None) != 'sm90'):
            return None
        family = 'split_k_dense_glu'
        variant = 'projection' if node.op in {_ntt_SplitKDenseGluProjection.op_name, _ftt_SplitKDenseGluProjection.op_name} else 'epilogue'
        variants = tuple(context.configure_implementation(value)
                         for value in context.implementations(family) if value.variant == variant)
        if not variants:
            return None
        return TritonCandidateProposal(variants, context.choose_default(family, variants))


__all__ = ['SplitKDenseGluCandidateProvider']
