# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from flagmega import ir as fm
from flagmega.compiler.core.codegen.triton.families.selection import (
    TritonCandidateProposal,
    TritonCandidateProviderRegistry,
)
from flagmega.compiler.core.codegen.triton.selection import TritonTirSelectionPolicy
from flagmega.compiler.targets import NvidiaSm90Target


def test_injected_provider_extends_selector_without_editing_central_policy():

    class UnitProvider:
        op_names = frozenset({"unit.identity"})

        def propose(self, node, context):
            del node, context
            return TritonCandidateProposal((fm.Candidate(
                "tir.unit.identity",
                {"family": "unit", "variant": "identity"},
                {"portable_triton": True},
            ), ), "tir.unit.identity")

    registry = TritonCandidateProviderRegistry()
    registry.add(UnitProvider())
    policy = TritonTirSelectionPolicy(lambda _node, values, _module, **_kwargs: values, registry)
    target = NvidiaSm90Target(tir_selection_policy=policy)
    builder = fm.IRBuilder(dialect="high_level", stage="distribute")
    value_type = fm.tensor_type("float32", (16, ))
    value = builder.var("value", value_type, id="value")
    result = builder.call("unit.identity", (value, ), value_type, id="result")
    builder.function("main", (value, ), (result, ))

    proposed = target.tir_selection_policy.propose(builder.build(entry="main"), target)

    point = next(point for point in proposed.selection_points if point.id == "tir.result")
    assert point.default_candidate == "tir.unit.identity"
    assert proposed.selection_map[point.id].candidate_id == "tir.unit.identity"
