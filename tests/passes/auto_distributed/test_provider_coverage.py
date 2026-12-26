# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import pytest

from flagmega import ir as fm
from flagmega.errors import IRVerificationError
from flagmega.passes.distributed import (
    DistributedCandidateProviderRegistry,
    TypeInferenceCandidateProvider,
    build_search_graph,
)
from flagmega.passes.distributed.providers.attention import RaggedPagedAttentionCandidateProvider
from flagmega.targets import NvidiaSm90Target


def _registry(target):
    registry = DistributedCandidateProviderRegistry()
    target.register_auto_distributed_candidate_providers(registry)
    return registry


def _silu_module() -> fm.IRModule:
    builder = fm.IRBuilder(dialect="high_level", stage="plan-layout")
    value_type = fm.tensor_type("bfloat16", (1, 128))
    value = builder.var("value", value_type, id="value")
    output = builder.call("math.silu", (value, ), value_type, id="output")
    builder.function("main", (value, ), (output, ))
    return builder.build(entry="main")


def test_reviewed_unary_provider_uses_op_inference_and_has_nonzero_work():
    target = NvidiaSm90Target()
    graph = build_search_graph(
        _silu_module(),
        target.distributed_placements(_silu_module())[0],
        _registry(target),
        target.distributed_reshard_realization_policy(),
    )
    bucket = graph.bucket_map["output"]
    candidate = bucket.candidates[0]

    assert bucket.executable
    assert candidate.reason == "operation-type-inference-sbp"
    assert candidate.operation_cost > 0
    assert candidate.objective_model == graph.operation_cost_model.identity
    assert isinstance(candidate.return_type, fm.DistributedType)


def test_unknown_compute_op_cannot_use_silent_broadcast_fallback():
    target = NvidiaSm90Target()
    value_type = fm.tensor_type("bfloat16", (1, 16))
    value = fm.Node("value", "builtin.var", (), value_type, attrs={"name": "value"})
    # GatedDeltaNet must be decomposed before AutoDistribution and therefore
    # deliberately has no provider at this stage.
    unknown = fm.Node("output", "nn.gated_delta_net", (value.id, ), value_type)
    module = fm.IRModule(
        "high_level",
        "packed",
        (value, unknown),
        (fm.Function("main", (value.id, ), (unknown.id, )), ),
        "main",
    )

    with pytest.raises(IRVerificationError, match="no reviewed candidate provider"):
        build_search_graph(
            module,
            target.distributed_placements(module)[0],
            _registry(target),
            target.distributed_reshard_realization_policy(),
        )
