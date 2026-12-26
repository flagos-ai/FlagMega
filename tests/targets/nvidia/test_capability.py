# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import pytest

from flagmega import ir as fm
from flagmega.errors import IRSchemaError, IRVerificationError
from flagmega.targets import NvidiaSm90Target, Sm90Capability


from tests.targets.nvidia.test_implementation_model import _dense_module


def test_capability_schema_round_trips_and_derives_features():
    capability = Sm90Capability(
        supports_fp8_mma=False,
        supports_tma=False,
        supports_warp_specialize=False,
    )

    loaded = Sm90Capability.from_data(capability.to_data())

    assert loaded == capability
    assert loaded.features == frozenset({
        "fp8",
        "async_copy",
        "cooperative_grid",
        "grid_sync",
        "mma_v3",
        "wmma",
        "ptx",
        "pdl",
    })
    assert loaded.missing(("tma", "fp8_mma")) == ("fp8_mma", "tma")


def test_capability_rejects_non_sm90_and_invalid_machine_limits():
    with pytest.raises(IRSchemaError, match="9.x"):
        Sm90Capability(compute_capability=(8, 0))
    with pytest.raises(IRSchemaError, match="cannot exceed"):
        Sm90Capability(max_threads_per_block=2048, max_threads_per_sm=1024)
    with pytest.raises(IRSchemaError, match="supports_tma must be bool"):
        Sm90Capability(supports_tma=1)


def test_tir_proposal_filters_unsupported_candidates_and_repairs_default():
    from dataclasses import replace

    model = NvidiaSm90Target().triton_implementation_model
    fallback = model.implementation("tir.dense_matmul.scalar_gemv")
    accelerated = replace(fallback, id="test.fp8_gemv", requires=("fp8_mma",))
    model = replace(model, implementations=(accelerated, fallback),
                    preferences={"dense_matmul": (accelerated.id, fallback.id)})
    target = NvidiaSm90Target(Sm90Capability(supports_fp8_mma=False),
                             triton_implementation_model=model)
    proposed = target.tir_selection_policy.propose(_dense_module(), target)
    point = next(value for value in proposed.selection_points if value.id == "tir.output")
    assert tuple(value.id for value in point.candidates) == (fallback.id,)
    assert point.default_candidate == fallback.id
    assert proposed.selection_map[point.id].candidate_id == fallback.id
    target.verify_ir(proposed)


def test_verifier_rejects_agent_inserted_unsupported_candidate():
    target = NvidiaSm90Target(Sm90Capability(supports_tma=False))
    candidate = fm.Candidate(
        "tir.unit.tma",
        {"family": "unit", "variant": "tma"},
        {"requires": ("tma", )},
    )
    point = fm.SelectionPoint(
        "tir.unit",
        "tir",
        (candidate, ),
        candidate.id,
        owner="unit",
    )
    module = fm.IRModule(
        "high_level",
        "fuse-regions",
        (),
        (),
        "main",
        selection_points=(point, ),
    )

    with pytest.raises(IRVerificationError, match="unavailable features.*tma"):
        target.verify_ir(module)
