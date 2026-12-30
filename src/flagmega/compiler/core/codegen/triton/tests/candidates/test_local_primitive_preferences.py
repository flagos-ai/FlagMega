# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace

import pytest
from flagmega import ir as fm
from flagmega.compiler.ops.tensor.codegen.triton.select import TensorTransformCandidateProvider
from flagmega.compiler.ops.elementwise.codegen.triton.reduce import ReductionCandidateProvider
from flagmega.compiler.core.codegen.triton.families.selection.core import TritonCandidateContext
from flagmega.compiler.core.codegen.triton.implementation import TritonImplementation, TritonImplementationModel

from flagmega.ir.ops.tests.primitive_helpers import primitive_module
from flagmega.ir.ops.tests.tensors.test_concat_local_contract import concat_module


@pytest.mark.parametrize("op,attrs,provider", [
    ("nn.softmax", {}, ReductionCandidateProvider()),
    ("tensors.broadcast_to", {"shape": (2, 3, 7)}, TensorTransformCandidateProvider()),
])
def test_local_primitive_provider_respects_target_preference_over_catalog_order(op, attrs, provider):
    module = primitive_module(fm.get_definition(op), (fm.tensor_type("float32", (3, 7)), ), **attrs)
    family = op.split(".")[1]
    local = TritonImplementation(f"tir.{family}.portable", family, "portable", {"elements_per_program": 128},
                                 {"indexing": "local"}, priority=10)
    tuned = replace(local, id=f"tir.{family}.tuned", variant="tuned", parameters={"elements_per_program": 256},
                    priority=100)
    model = TritonImplementationModel((local, tuned), name="unit-tuned")
    context = TritonCandidateContext(module, None, {}, {}, {}, frozenset(), False, model)
    proposal = provider.propose(module.node_map["output"], context)
    assert tuple(candidate.id for candidate in proposal.candidates) == (local.id, tuned.id)
    assert proposal.default_candidate == tuned.id


def test_concat_wide_tile_is_selected_only_for_an_extent_that_covers_it():
    local128 = TritonImplementation("tir.concat.portable128", "concat", "portable", {"elements_per_program": 128},
                                    {"indexing": "local"}, priority=10)
    local2048 = TritonImplementation("tir.concat.portable2048", "concat", "portable", {"elements_per_program": 2048},
                                     {"indexing": "local"}, priority=100)
    model = TritonImplementationModel((local128, local2048), name="concat-tiles")

    def proposal(shape):
        module = concat_module(((1, shape), (1, shape)))
        context = TritonCandidateContext(module, None, {}, {}, {}, frozenset(), False, model)
        return TensorTransformCandidateProvider().propose(module.node_map["output"], context)

    assert tuple(candidate.id for candidate in proposal(32).candidates) == (local128.id, )
    assert tuple(candidate.id for candidate in proposal(1024).candidates) == (local128.id, local2048.id)
