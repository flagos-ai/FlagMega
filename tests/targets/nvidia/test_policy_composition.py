# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from flagmega.compiler.core.codegen.triton.lowering import TritonTirLoweringPolicy
from flagmega.compiler.core.codegen.triton.selection import TritonTirSelectionPolicy
from flagmega.compiler.core.codegen.triton.families.microkernel import (
    TritonMicroKernelSelectionPolicy, )
from flagmega.compiler.core.passes.distributed.policy import FttDistributionPolicy
from flagmega.compiler.core.passes.tir.bufferize import FttBufferizationPolicy
from flagmega.compiler.core.passes.vectorize.packing import FttPackingPolicy
from flagmega.compiler.core.passes.vectorize.rules.policy import FttVectorizationPolicy
from flagmega.compiler.targets import (
    ConfiguredTarget,
    NvidiaSm90Machine,
    NvidiaSm90Target,
    ConfiguredTarget,
)
from flagmega.compiler.core.targets.selection import CapabilitySelectionPolicy


def test_pyftt_backend_is_a_policy_facade_over_a_machine():
    target = NvidiaSm90Target()

    assert isinstance(target, ConfiguredTarget)
    assert isinstance(target, ConfiguredTarget)
    assert isinstance(target.machine, NvidiaSm90Machine)
    assert isinstance(target.vectorization_policy, FttVectorizationPolicy)
    assert isinstance(target.distribution_policy, FttDistributionPolicy)
    assert type(target.packing_policy) is FttPackingPolicy
    assert isinstance(target.selection_policy, CapabilitySelectionPolicy)
    assert isinstance(target.tir_selection_policy, TritonTirSelectionPolicy)
    assert isinstance(target.tir_lowering_policy, TritonTirLoweringPolicy)
    assert isinstance(
        target.microkernel_selection_policy,
        TritonMicroKernelSelectionPolicy,
    )
    assert isinstance(target.bufferization_policy, FttBufferizationPolicy)


def test_sm90_target_delegates_rule_registration_to_injected_ftt_policy():

    class VectorPolicy:

        def register_rules(self, registry):
            registry.append("rules")

        def register_propagation_rules(self, registry):
            registry.append("propagation")

    target = NvidiaSm90Target(vectorization_policy=VectorPolicy())
    registry = []
    target.register_auto_vectorize_rules(registry)
    target.register_pack_propagation_rules(registry)
    assert registry == ["rules", "propagation"]


def test_generic_ftt_options_do_not_serialize_sm90_qkv_asset_geometry():
    snapshot = NvidiaSm90Target().options.to_data()

    assert "packing_qkv_block_k" not in snapshot
    assert "packing_qkv_local_n_alignment" not in snapshot
