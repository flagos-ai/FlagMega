# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Leaf candidates must use the target's split contract, as in reference."""

from dataclasses import replace

from flagmega import ir as fm
from flagmega.compiler.core.passes.distributed import DistributedCandidateContext
from .helpers import matmul_module


class _CyclicPolicy:
    identity = "test-cyclic/v1"

    def __init__(self):
        self.queries = []

    def get_candidates(self, context):
        self.queries.append(context)
        return (fm.SBP.split_block_cyclic(context.hierarchy_axes, 1), )


def test_context_leaf_types_match_portable_default_and_change_with_target():
    module = matmul_module()
    node = module.node_map["output"]
    tensor = module.node_map[node.inputs[0]].type
    placement = fm.Placement((2, 4), "yx", "bb")
    context = DistributedCandidateContext(module, node, placement, ((), ()))

    portable = context.leaf_candidate_types(tensor)

    assert portable == tuple(
        fm.DistributedType(tensor, policies, placement) for policies in fm.leaf_candidate_policies(tensor, placement))
    cyclic = replace(context, split_candidate_provider=_CyclicPolicy()).leaf_candidate_types(tensor)
    assert cyclic != portable
    assert len(cyclic) == len(portable) == 4
