# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Scalar FTT policies for one ESP32-P4 Linux hart."""

from flagmega.compiler.core.passes.distributed.cost.operation_cost import DistributedOperationCostModel
from flagmega.compiler.core.passes.distributed.cost.reshard_cost import DistributedReshardCostModel
from flagmega.compiler.core.passes.tir.bufferize.plan_builder import BufferizationOptions
from flagmega.compiler.core.targets.options import FttTargetOptions
from flagmega.compiler.core.targets.package import plan_call_graph_package
from flagmega.compiler.core.targets.selection import CapabilitySelectionPolicy
from flagmega.compiler.targets.espressif.esp32p4.capability import EspressifEsp32p4Capability
from flagmega.contracts.tir_backend import default_tir_backend
from flagmega.errors import IRVerificationError
from flagmega.ir import Placement


class EspressifEsp32p4Machine:
    name = "espressif-esp32p4"
    policy_version = "espressif-esp32p4-machine/v1"
    codegen_platform = "espressif"
    codegen_architecture = "esp32p4"

    def __init__(self, capability=None):
        self.capability = capability or EspressifEsp32p4Capability()

    def default_ftt_options(self):
        return FttTargetOptions((Placement((1,), "x", "b"),), 4, 1, 4, 1)

    def triton_implementation_model(self, supplied=None):
        if supplied is not None:
            return supplied
        from flagmega.compiler.core.targets.hardware_model import load_hardware_model

        return default_tir_backend().load_catalog(load_hardware_model(self.name), capability=self.capability)

    def bufferization_options(self):
        return BufferizationOptions.generic(alignment=16)

    def distributed_operation_cost_model(self):
        return DistributedOperationCostModel(identity="espressif-esp32p4-single-owner/v1")

    def distributed_reshard_cost_model(self):
        return DistributedReshardCostModel(operation_cost_model=self.distributed_operation_cost_model())

    def selection_policy(self, options):
        return CapabilitySelectionPolicy()

    def annotate_workspaces(self, node, candidates, module, *, mesh_hierarchy):
        return candidates

    def plan_launch(self, module, kernels):
        return {"num_warps": 1}

    def plan_codegen_package(self, module, kernels, options):
        return plan_call_graph_package(module, kernels, self.capability.package_profile, self.capability)

    def verify(self, module, *, target_name, target_backend, policy_version, target_options, implementation_model):
        expected = {
            "target": target_name,
            "target_backend": target_backend,
            "target_machine": self.name,
            "target_machine_policy": self.policy_version,
        }
        for key, value in expected.items():
            if key in module.metadata and module.metadata[key] != value:
                raise IRVerificationError(f"ESP32-P4 target identity mismatch for {key}.", stage=module.stage)
        launch = module.metadata.get("launch_contract", {})
        if launch.get("cooperative_grid") or launch.get("num_warps", 1) != 1:
            raise IRVerificationError("ESP32-P4 requires single-hart execution.", stage=module.stage)
