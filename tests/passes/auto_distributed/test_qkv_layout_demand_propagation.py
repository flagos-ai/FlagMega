# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import pytest

from flagmega import ir as fm
from flagmega.compiler.core.passes.distributed.search.candidates import (
    DistributedCandidate,
    DistributedCandidateProviderBase,
    DistributedCandidateProviderRegistry,
)
from flagmega.compiler.core.passes.distributed.providers.core import TypeInferenceCandidateProvider
from flagmega.compiler.core.passes.distributed.materialize.realization import FttDistributedReshardRealizationPolicy
from flagmega.compiler.core.passes.distributed.search.search import build_search_graph, solve_search_graph
from flagmega.compiler.core.passes.distributed.materialize.materializer import DistributedMaterializer
from flagmega.compiler.targets.nvidia.machine import NvidiaSm90Machine


def test_structural_projection_does_not_query_whole_tuple_reshards(monkeypatch):
    tensor = fm.tensor_type("float32", (8, ))

    class Graph(fm.Module):

        def forward(self):
            source = self.input("source", fm.TupleType((tensor, tensor)))
            self.function("main", (source, ), (fm.F.tensors.get_item(source, 0), ))

    queries = []
    namespace = build_search_graph.__globals__
    original = namespace["_reshard_plans"]

    def plans(source, target, *args):
        if isinstance(source, fm.TupleType):
            queries.append((source, target))
        return original(source, target, *args)

    monkeypatch.setitem(namespace, "_reshard_plans", plans)
    build_search_graph(
        Graph(dialect="high_level", stage="plan-layout", entry="main").build(), fm.Placement((2, 4), "yx", "bb"),
        DistributedCandidateProviderRegistry(), FttDistributedReshardRealizationPolicy())
    assert not queries


def test_unavailable_tuple_destination_reshards_only_the_projected_field():
    mesh = fm.Placement((2, 4), "yx", "bb")
    tensor = fm.tensor_type("float32", (8, ))
    broad = fm.DistributedType(tensor, (fm.SBP.broadcast(), ), mesh)
    target = fm.DistributedType(tensor, (fm.SBP.split_contiguous((1, ), 2), ), mesh)

    class Graph(fm.Module):

        def forward(self):
            source = self.input("source", fm.TupleType((tensor, tensor)))
            field = fm.F.tensors.get_item(source, 1, name="field")
            consumed = fm.F.math.silu(field, name="consume")
            self.function("main", (source, ), (consumed, ))

    class Source(DistributedCandidateProviderBase):
        op_names = frozenset({"builtin.var"})
        allows_partial_inputs = False
        is_exhaustive = True

        def _enumerate_candidates(self, context):
            return (DistributedCandidate("source", fm.TupleType((broad, broad)), (), 0, "fixed-tuple-abi"), )

    class Consumer(DistributedCandidateProviderBase):
        op_names = frozenset({"math.silu"})
        allows_partial_inputs = False
        is_exhaustive = True

        def _enumerate_candidates(self, context):
            return (DistributedCandidate("consume", target, (target, ), 0, "fixed-consumer-layout"), )

    module = Graph(dialect="high_level", stage="plan-layout", entry="main").build()
    registry = DistributedCandidateProviderRegistry()
    registry.add(Source())
    registry.add(Consumer())
    graph = build_search_graph(module, mesh, registry, FttDistributedReshardRealizationPolicy())
    assert not any(site.consumer_id == "field" for site in graph.reshard_sites)
    assert any(site.producer_id == "field" and site.consumer_id == "consume" for site in graph.reshard_sites)
    result = fm.verify_module(DistributedMaterializer(solve_search_graph(graph), policy="test").run())
    assert result.node_map["field"].type == broad
    adapter = result.node_map[result.node_map["consume"].inputs[0]]
    assert adapter.inputs == ("field", )
    assert adapter.type == target
