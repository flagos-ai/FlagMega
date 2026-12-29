# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""SpacemiT K3 baseline target and graph policy."""

from flagmega.compiler.core.passes.vectorize.packing import FttPackingPolicy
from flagmega.compiler.core.targets.base import register_builtin_target
from flagmega.compiler.core.targets.plugin import ConfiguredTarget
from flagmega.compiler.targets.spacemit.k3.machine import SpacemitK3Machine
from flagmega.compiler.targets.spacemit.k3.selection import K3BufferPlanningSelection
from flagmega.errors import CodegenError


class SpacemitK3PackingPolicy(FttPackingPolicy):
    """The native runner reads logical weights with strided addressing."""

    def candidate_points(self, module, **options):
        return ()


@register_builtin_target
class SpacemitK3Target(ConfiguredTarget):
    name = "spacemit-k3"
    policy_version = "spacemit-k3-ftt/v1"
    specializes_buckets_before_fusion = True

    def __init__(self, capability=None, *, options=None, codegen_backend=None,
                 bufferize_opt_level=None, triton_implementation_model=None):
        if codegen_backend not in (None, "cpp"):
            raise CodegenError("SpacemiT K3 requires the C++ backend.")
        machine = SpacemitK3Machine(capability)
        active_options = options or machine.default_ftt_options()
        super().__init__(
            machine, target_name=self.name, policy_version=self.policy_version,
            options=active_options, codegen_backend="cpp", bufferize_opt_level=bufferize_opt_level,
            packing_policy=SpacemitK3PackingPolicy(
                vector_bytes=active_options.packing_vector_bytes, k_pack=active_options.packing_k_pack,
            ),
            triton_implementation_model=triton_implementation_model,
            tir_selection_policy=K3BufferPlanningSelection(),
        )

    def implementation_catalog(self, backend_name=None):
        if backend_name in (None, "cpp", "triton"):
            return self.triton_implementation_model
        return None

    def plan_execution_programs(self, module, kernels):
        if "kernel_program_partition" in module.metadata:
            raise CodegenError("SpacemiT K3 uses a serial call graph and cannot schedule explicit device programs.",
                               stage=module.stage)
        return module

    def pre_post_ops_rules(self):
        return ()
