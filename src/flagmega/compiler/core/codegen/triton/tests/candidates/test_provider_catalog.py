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


def test_op_owned_cost_loader_verify_and_target_selection_hooks_are_registered():
    from flagmega.compiler.core.codegen.triton.cost_hooks import family_cost_hooks, op_grid_hook
    from flagmega.compiler.core.codegen.triton.families.selection.core import (
        _TRANSACTIONAL_VERIFY_FAMILIES,
        TritonCandidateContext,
    )
    from flagmega.compiler.core.codegen.triton.families.selection.loader import (
        _CATALOG_GRID_EXPANDERS,
        _HOST_DESCRIPTOR_ARGUMENTS,
        _PLATFORM_TEMPLATED_VARIANTS,
        _ensure_loader_hooks_loaded,
    )
    from flagmega.compiler.core.codegen.triton.implementation import TritonImplementation, TritonImplementationModel
    from flagmega.compiler.targets.nvidia.sm120.target import NvidiaSm120Target
    from flagmega.compiler.targets.spacemit.k3.selection import K3BufferPlanningSelection
    from flagmega.compiler.targets.spacemit.k3.target import SpacemitK3Target

    for family in (
        "dense_matmul",
        "dense_matmul_glu",
        "block_fp8",
        "matmul_glu",
        "routed_bank_gate_up",
        "routed_bank_down",
        "staged_routing",
        "gdn_recurrent",
        "paged_attention_gated_combine",
        "gated_residual_inject",
        "greedy_sample",
    ):
        assert family_cost_hooks(family) is not None, f"missing cost hooks for {family}"

    assert op_grid_hook("nn.rms_norm_rope") is not None

    _ensure_loader_hooks_loaded()
    assert ("block_fp8", "mma") in _PLATFORM_TEMPLATED_VARIANTS
    assert ("matmul_glu", "mma") in _PLATFORM_TEMPLATED_VARIANTS
    assert _HOST_DESCRIPTOR_ARGUMENTS["dense_matmul"] == ("rhs",)
    assert _HOST_DESCRIPTOR_ARGUMENTS["dense_matmul_glu"] == ("gate_weight", "up_weight")
    assert "split_n_gemv" in _CATALOG_GRID_EXPANDERS

    from flagmega.ir.schemas.shape_bucket import BINDING_KEY, SPECULATIVE_VERIFY_ROLE

    builder = fm.IRBuilder(
        dialect="high_level",
        stage="distribute",
        metadata={
            "speculative_state_abi": 1,
            BINDING_KEY: {"role": SPECULATIVE_VERIFY_ROLE},
            "sm120_lazy_gdn_commit": True,
        },
    )
    value_type = fm.tensor_type("float32", (16,))
    value = builder.var("value", value_type, id="value")
    builder.function("main", (value,), (value,))
    module = builder.build(entry="main")
    ctx = TritonCandidateContext(
        module=module,
        target=None,
        projection_norm_matches={},
        projection_logits_matches={},
        norm_consumer_matches={},
        reusable_node_ids=frozenset(),
        cooperative_grid=False,
        implementation_model=TritonImplementationModel(()),
    )
    candidate = ctx.configure_implementation(
        TritonImplementation("tir.gdn_recurrent.probe", "gdn_recurrent", "probe", {}, {}),
    )
    assert "gdn_recurrent" in _TRANSACTIONAL_VERIFY_FAMILIES
    assert candidate.parameters["transactional_verify"] is True
    assert candidate.parameters["lazy_gdn_commit"] is True

    assert isinstance(NvidiaSm120Target().tir_selection_policy, TritonTirSelectionPolicy)
    assert isinstance(SpacemitK3Target().tir_selection_policy, K3BufferPlanningSelection)
