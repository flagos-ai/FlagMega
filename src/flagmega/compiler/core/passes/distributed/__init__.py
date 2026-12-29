# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""AutoDistributed public pass namespace."""

from flagmega.compiler.core.passes.distributed.cost.operation_cost import DistributedOperationCostModel
from flagmega.compiler.core.passes.distributed.cost.reshard_cost import DistributedReshardCostModel
from flagmega.compiler.core.passes.distributed.materialize.materializer import DistributedMaterializer
from flagmega.compiler.core.passes.distributed.materialize.realization import (
    CanonicalStorageReshardRealizationPolicy,
    DistributedReshardRealization,
    DistributedReshardRealizationContext,
    DistributedReshardRealizationPolicy,
    DistributedReshardSourceKind,
    DistributedReshardUsageKind,
    FttDistributedReshardRealizationPolicy,
    PyFttDistributedReshardRealizationPolicy,
)
from flagmega.compiler.core.passes.distributed.materialize.reshard import (
    DistributedReshardPlan,
    DistributedReshardPlanner,
    can_box,
    reshard_plan_cost,
    reshard_step_cost,
)
from flagmega.compiler.core.passes.distributed.materialize.reshard_decomposition import (
    get_partial_reduce_scatter_intermediates,
)
from flagmega.compiler.core.passes.distributed.pass_driver import AutoDistributedPass
from flagmega.compiler.core.passes.distributed.policy import FttDistributionPolicy, lower_vectorization_contracts
from flagmega.compiler.core.passes.distributed.providers.core import TypeInferenceCandidateProvider
from flagmega.compiler.core.passes.distributed.search.candidates import (
    DistributedCandidate,
    DistributedCandidateContext,
    DistributedCandidateProvider,
    DistributedCandidateProviderBase,
    DistributedCandidateProviderRegistry,
    DistributedCandidateTuple,
)
from flagmega.compiler.core.passes.distributed.search.search import (
    CandidateBucket,
    ReshardSite,
    SearchGraph,
    SearchResult,
    build_search_graph,
    function_boundary_id,
    graph_dot,
    solve_search_graph,
)

__all__ = [
    'AutoDistributedPass',
    'CandidateBucket',
    'CanonicalStorageReshardRealizationPolicy',
    'ReshardSite',
    'DistributedCandidate',
    'DistributedCandidateContext',
    'DistributedCandidateProvider',
    'DistributedCandidateProviderRegistry',
    'DistributedCandidateTuple',
    'DistributedCandidateProviderBase',
    'DistributedMaterializer',
    'DistributedOperationCostModel',
    'TypeInferenceCandidateProvider',
    'FttDistributionPolicy',
    'DistributedReshardPlan',
    'DistributedReshardPlanner',
    'DistributedReshardCostModel',
    'DistributedReshardRealization',
    'DistributedReshardRealizationContext',
    'DistributedReshardRealizationPolicy',
    'DistributedReshardSourceKind',
    'DistributedReshardUsageKind',
    'FttDistributedReshardRealizationPolicy',
    'PyFttDistributedReshardRealizationPolicy',
    'SearchGraph',
    'SearchResult',
    'build_search_graph',
    'can_box',
    'get_partial_reduce_scatter_intermediates',
    'function_boundary_id',
    'graph_dot',
    'lower_vectorization_contracts',
    'reshard_plan_cost',
    'reshard_step_cost',
    'solve_search_graph',
]
