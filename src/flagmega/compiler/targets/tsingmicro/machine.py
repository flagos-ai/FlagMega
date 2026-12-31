# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""TsingMicro TX81 physical machine policy."""

from __future__ import annotations

from dataclasses import replace

from flagmega.compiler.core.passes.distributed.cost.operation_cost import DistributedOperationCostModel
from flagmega.compiler.core.targets.geometry import FttGeometryMachine
from flagmega.compiler.core.targets.hardware_model import load_hardware_model
from flagmega.compiler.core.targets.options import FttTargetOptions
from flagmega.compiler.targets.tsingmicro.capability import TsingmicroTx81Capability
from flagmega.contracts.tir_backend import default_tir_backend
from flagmega.ir import Placement

_TX81_BLOCK_LOCAL_MAX_BYTES = 1024 * 1024 * 1024


class TsingmicroTx81Machine(FttGeometryMachine):
    name = "tsingmicro-tx81"
    policy_version = "tsingmicro-tx81-machine/v0"
    codegen_platform = "tsingmicro"
    codegen_architecture = "tx81"

    def __init__(self, capability: TsingmicroTx81Capability | None = None, *, implementation_model=None):
        self.capability = capability or TsingmicroTx81Capability()
        if implementation_model is not None:
            from flagmega.compiler.targets.nvidia.shared_layout import verify_shared_workspaces

            verify_shared_workspaces(implementation_model)
        self._implementation_model = implementation_model

    def triton_implementation_model(self, supplied=None):
        if supplied is not None:
            return supplied
        if self._implementation_model is not None:
            return self._implementation_model
        return default_tir_backend().load_catalog(
            load_hardware_model(self.name), capability=self.capability,
        )

    def default_ftt_options(self) -> FttTargetOptions:
        return FttTargetOptions(
            placements=(Placement((1,), "x", "b"),),
            vector_lane_bytes=16,
            vector_max_axes=1,
            packing_vector_bytes=16,
            packing_k_pack=2,
        )

    def bufferization_options(self):
        from flagmega.compiler.targets.nvidia.memory import sm90_bufferization_options

        options = sm90_bufferization_options(self.capability)
        spaces = tuple(
            replace(space, maximum_bytes=_TX81_BLOCK_LOCAL_MAX_BYTES)
            if space.name == "block_local_data" else space
            for space in options.memory_spaces
        )
        return replace(options, memory_spaces=spaces)

    def plan_launch(self, module, kernel_nodes) -> dict[str, object]:
        from flagmega.compiler.targets.nvidia.launch import sm90_launch_parameters

        launch = dict(sm90_launch_parameters(module, kernel_nodes))
        launch["num_warps"] = min(int(launch["num_warps"]), 64)
        return launch

    def distributed_operation_cost_model(self):
        return DistributedOperationCostModel(identity="tsingmicro-tx81-single-owner/v0")

    def memory_synchronization_protocol(self, module):
        del module
        return None
