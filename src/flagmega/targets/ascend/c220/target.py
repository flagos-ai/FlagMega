# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""PyFTT facade for Ascend 910 machines."""

from dataclasses import replace

from flagmega.ir import ExecutionMesh, Placement
from flagmega.ir.schemas.execution_mesh import node_execution_mesh
from flagmega.targets.ascend import Ascend910Capability, Ascend910Machine
from flagmega.targets.core.options import FttTargetOptions
from flagmega.targets.core.plugin import ConfiguredTarget
from flagmega.targets.core.topology import DeviceTopologyProfile, _reconfigure_topology_target


class Ascend910Target(ConfiguredTarget):
    name = "ascend-910"
    policy_version = "pyftt-ascend-910/v1"
    codegen_platform = "ascend"
    codegen_architecture = "c220"
    ordinary_decode = True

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


    def register_post_decompose_passes(self, registry) -> None:
        if getattr(self, "codegen_backend", None) not in (None, "triton"):
            return
        registry.add("FormDsaAttention", self.graph_rewrite("form-dsa-attention"))
        registry.add("FormInterleavedProjection", self.graph_rewrite("form-interleaved-projection"))
        registry.add("FormDenseLinear", self.graph_rewrite("form-dense-linear"))
        registry.add("FuseRoutedExpertBanks", self.graph_rewrite("fuse-routed-expert-banks"))
