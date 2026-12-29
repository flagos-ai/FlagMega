# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace

from flagmega import ir as fm
from flagmega.compiler.core.passes.distributed import DistributedCandidateProviderRegistry, build_search_graph, solve_search_graph
from flagmega.compiler.core.passes.distributed.materialize.realization import (
    DistributedReshardRealization as Realization,
    DistributedReshardRealizationContext as Context,
    DistributedReshardSourceKind as Source,
    DistributedReshardUsageKind as Usage,
    FttDistributedReshardRealizationPolicy,
    PyFttDistributedReshardRealizationPolicy,
)
from flagmega.compiler.targets import NvidiaSm90Target


def _types():
    placement = fm.Placement((8, 16), "yx", "bb")
    tensor = fm.tensor_type(fm.vector_type("bfloat16", (8, )), (1, 256))
    broad = fm.DistributedType(tensor, (fm.SBP.broadcast(), fm.SBP.broadcast()), placement)
    split = replace(broad, axis_policies=(fm.SBP.broadcast(), fm.SBP.split_contiguous((0, 1), 2)))
    return broad, split


def test_canonical_internal_value_can_publish_at_a_function_return():
    broad, split = _types()
    context = Context(split, broad, Source.INTERNAL, Usage.FUNCTION_BOUNDARY)
    assert PyFttDistributedReshardRealizationPolicy().classify(context) is Realization.SHARDED_VIEW
    assert FttDistributedReshardRealizationPolicy().classify(context) is Realization.BOXING


def test_function_return_does_not_turn_partial_or_unknown_parameter_storage_into_a_view():
    broad, split = _types()
    policy = PyFttDistributedReshardRealizationPolicy()
    assert policy.classify(
        Context(replace(broad, partial=fm.SBP.partial((0, 1))), broad, Source.INTERNAL,
                Usage.FUNCTION_BOUNDARY)) is Realization.BOXING
    assert policy.classify(Context(split, broad, Source.FUNCTION_PARAMETER,
                                   Usage.FUNCTION_BOUNDARY)) is Realization.BOXING
