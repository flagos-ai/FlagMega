# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace

import pytest
import torch

from flagmega import ir as fm
from flagmega.errors import IRVerificationError
from flagmega.compiler.core.passes.vectorize.auto_vectorize import AutoVectorizePass
from flagmega.compiler.core.passes.vectorize.auto_vectorize import _default_candidate
from flagmega.compiler.core.passes.distributed.policy import lower_vectorization_contracts
from flagmega.compiler.core.evaluator import DictWeightResolver, TorchEvaluator
from flagmega.compiler.core.passes.vectorize.rules import VectorizeCandidate
from flagmega.compiler.core.selection import apply_plan, override_plan
from flagmega.compiler.targets import NvidiaSm90Target


def _module():

    class Graph(fm.Module):

        def __init__(self):
            super().__init__(dialect="high_level", stage="rewrite-graph", entry="main")

        def forward(self):
            value_type = fm.tensor_type("bfloat16", (2, 16))
            lhs = self.input("lhs", value_type, id="lhs")
            rhs = self.input("rhs", value_type, id="rhs")
            root = fm.F.math.add(lhs, rhs, name="root")
            self.function("main", (lhs, rhs), (root, ))

    return Graph().build()


def test_proposal_is_idempotent_and_records_every_target_executable_candidate():
    target = NvidiaSm90Target()
    proposed = AutoVectorizePass.propose(_module(), target)
    point = proposed.selection_points[0]
    assert point.id == "vectorization.root"
    assert point.owner == "root"
    assert [candidate.id for candidate in point.candidates] == [
        "vectorization.scalar",
        "vectorization.axes_0",
        "vectorization.last_axis",
    ]
    assert proposed.selection_map[point.id].candidate_id == "vectorization.last_axis"
    assert AutoVectorizePass.propose(proposed, target) == proposed


def test_scalar_selection_keeps_original_graph():
    target = NvidiaSm90Target()
    proposed = AutoVectorizePass.propose(_module(), target)
    selected = apply_plan(
        proposed,
        override_plan(proposed, (("vectorization.root", "vectorization.scalar"), )),
    )
    result = AutoVectorizePass.run(selected, target)
    assert result.node_map["root"].op == "math.add"
    assert all("plan-layout" not in node.op for node in result.nodes)


def test_selected_candidate_is_extracted_as_multi_node_egraph_alternative():
    target = NvidiaSm90Target()
    proposed = AutoVectorizePass.propose(_module(), target)
    result = AutoVectorizePass.run(proposed, target)
    compute, = (node for node in result.nodes if node.op == "math.vectorized_binary")
    assert compute.attrs["binary_op"] == "add"
    assert result.node_map["root"].type == proposed.node_map["root"].type
    assert result.function_map["main"].outputs == ("root", )
    assert result.selection_points[0].owner == "root"


def test_apply_requires_a_selection_record():
    target = NvidiaSm90Target()
    proposed = replace(AutoVectorizePass.propose(_module(), target), selections=())
    with pytest.raises(IRVerificationError, match="has no applied selection"):
        AutoVectorizePass.run(proposed, target)


def test_apply_rejects_candidate_that_is_no_longer_legal():
    target = NvidiaSm90Target()
    proposed = AutoVectorizePass.propose(_module(), target)
    vector_type = fm.tensor_type(fm.vector_type("bfloat16", (8, )), (2, 2))
    nodes = tuple(replace(node, type=vector_type) for node in proposed.nodes)
    edited = replace(proposed, nodes=nodes)
    with pytest.raises(IRVerificationError, match="is no longer legal"):
        AutoVectorizePass.run(edited, target)


def test_apply_ignores_non_vectorization_selection_points():
    target = NvidiaSm90Target()
    proposed = AutoVectorizePass.propose(_module(), target)
    unrelated = fm.SelectionPoint(
        "packing.root",
        "packing",
        (fm.Candidate("logical"), ),
        "logical",
        owner="root",
    )
    result = AutoVectorizePass.run(
        replace(proposed, selection_points=(*proposed.selection_points, unrelated)),
        target,
    )
    assert (result.node_map["root"].op == "tensors.repack" and "lanes" not in result.node_map["root"].attrs and ("axis" in result.node_map["root"].attrs or "axes" in result.node_map["root"].attrs))


def test_apply_rejects_rule_not_registered_by_current_target():
    proposed = AutoVectorizePass.propose(_module(), NvidiaSm90Target())

    class MissingBinaryTarget(NvidiaSm90Target):

        def register_auto_vectorize_rules(self, registry):
            return None

    with pytest.raises(IRVerificationError, match="did not register selected vectorization rule"):
        AutoVectorizePass.run(proposed, MissingBinaryTarget())


def test_default_candidate_falls_back_to_registration_order():
    candidate = VectorizeCandidate("custom", "Rule", (0, ), (8, ), {}, {})
    assert _default_candidate((candidate, )) == "custom"
