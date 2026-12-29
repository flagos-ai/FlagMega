# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from flagmega import ir as fm
from flagmega.compiler.core.codegen.triton.implementation import (
    TritonImplementation,
    TritonImplementationModel,
)
from flagmega.compiler.core.targets.selection import CapabilitySelectionPolicy
from flagmega.compiler.core.codegen.triton.families.microkernel import (
    TritonMicroKernelSelectionPolicy,
    default_triton_microkernel_registry,
)


def implementation_model() -> TritonImplementationModel:
    implementations = (
        TritonImplementation(
            "test.qkv.scalar",
            "qkv_parallel_linear",
            "scalar",
            {"block_n": 8, "block_k": 64},
            {"input_kind": "fused_rhs", "rhs_layout": "k_major"},
            facts={"portable_reference": True},
        ),
        TritonImplementation(
            "test.qkv.pipeline",
            "qkv_parallel_linear",
            "pipeline",
            {"block_n": 64, "block_k": 128, "stages": 2},
            {"input_kind": "fused_rhs", "rhs_layout": "k_major"},
            requires=("async_matrix", ),
        ),
    )
    return TritonImplementationModel(
        implementations,
        {"qkv_parallel_linear": ("test.qkv.pipeline", "test.qkv.scalar")},
        "test-machine/v1",
    )


class StubCapability:

    def __init__(self, supported=("async_matrix", )) -> None:
        self.supported = frozenset(supported)

    def supports(self, requirements) -> bool:
        return set(requirements).issubset(self.supported)


class StubTarget:
    policy_version = "test-target/v1"

    def __init__(self, *, supported=("async_matrix", )) -> None:
        self.capability = StubCapability(supported)
        self.triton_implementation_model = implementation_model()
        self.selection_policy = CapabilitySelectionPolicy()
        self.microkernel_selection_policy = TritonMicroKernelSelectionPolicy(default_triton_microkernel_registry())

    def add_default_selections(self, module, points, rationale, *, policy_version=None):
        return self.selection_policy.add_defaults(
            module,
            points,
            rationale,
            capability=self.capability,
            target_name="test-target",
            policy_version=policy_version or self.policy_version,
        )

    def propose_microkernels(self, module):
        return self.microkernel_selection_policy.propose(module, self)

    def plan_storage_alignments(self, module):
        from flagmega.compiler.core.passes.tir.lowering.plan_storage_alignments import plan_storage_alignments
        return plan_storage_alignments(module, self.microkernel_selection_policy.registry,
                                       self.triton_implementation_model, capability=self.capability)

    def select_microkernels(self, module):
        return self.microkernel_selection_policy.apply(module, self)

    def verify(self, module) -> None:
        del module
