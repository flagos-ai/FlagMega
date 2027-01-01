# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""PyFTT facade for Ascend 910 machines."""

from dataclasses import replace

from flagmega.compiler.core.targets.base import register_builtin_target
from flagmega.compiler.core.targets.options import FttTargetOptions
from flagmega.compiler.core.targets.plugin import ConfiguredTarget
from flagmega.compiler.core.targets.topology import DeviceTopologyProfile, _reconfigure_topology_target
from flagmega.compiler.targets.ascend import Ascend910Capability, Ascend910Machine
from flagmega.ir import ExecutionMesh, Placement
from flagmega.ir.schemas.execution_mesh import node_execution_mesh


@register_builtin_target
class Ascend910Target(ConfiguredTarget):
    name = "ascend-910"
    policy_version = "pyftt-ascend-910/v1"
    codegen_platform = "ascend"
    codegen_architecture = "c220"
    ordinary_decode = True
    merge_independent_vector_siblings = True
    merge_single_cta_entry = False

    def __init__(
        self, capability: Ascend910Capability | None = None, *,
        topology: DeviceTopologyProfile | str | None = None,
        options: FttTargetOptions | None = None, triton_implementation_model=None, **policies,
    ) -> None:
        self._explicit_placement = options is not None
        machine = Ascend910Machine(capability, topology=topology, implementation_model=triton_implementation_model)
        super().__init__(
            machine, target_name=self.name, policy_version=self.policy_version, options=options,
            triton_implementation_model=triton_implementation_model, **policies,
        )

    def with_placement(self, placement: Placement) -> "Ascend910Target":
        if not isinstance(placement, Placement):
            raise TypeError("placement must be a Placement")
        return _reconfigure_topology_target(self, self.machine.topology, placement=placement)

    def with_topology(self, topology: DeviceTopologyProfile | str) -> "Ascend910Target":
        return _reconfigure_topology_target(self, topology)

    def allow_scalar_boundary_repack_avoidance(self, module) -> bool:
        return self.execution_domain_policy.supports_quantized_expert_decode(module, weight_encoding="q4_0")

    def _ordinary_domains(self, module):
        mesh = ExecutionMesh.fixed((1,), axes=("b",)).to_data()
        nodes = tuple(
            replace(node, metadata={
                **node.metadata, "execution_mesh": mesh, "kernel_program_kind": "ordinary",
            })
            if node_execution_mesh(node) is None
            and node.metadata.get("kernel_program_kind") in (None, "ordinary")
            and not node.op.startswith("builtin.")
            else node for node in module.nodes
        )
        return replace(module, nodes=nodes)

    prepare_distribution_search = _ordinary_domains

    def canonicalize_tir_weights(self, module, *, final=False):
        if not final or self.codegen_backend not in (None, "triton"):
            return module
        from flagmega.compiler.targets.ascend.planar_q4_weights import canonicalize_ascend_planar_q4_weights

        return canonicalize_ascend_planar_q4_weights(module, vector_cores=self.machine.capability.vector_core_num)
