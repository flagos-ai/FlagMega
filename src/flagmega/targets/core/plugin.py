# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Default TargetPlugin services and adapter for the existing target API."""

from __future__ import annotations

from flagmega.contracts import TargetPlugin
from flagmega.contracts.target import Target
from flagmega.ir import IRModule, StorageLayout, verify_module
from flagmega.targets.core.hardware_model import CostCalibration, HardwareModel, load_hardware_model


class BaseTargetPlugin(TargetPlugin):
    def __init__(self, hardware: HardwareModel | str, *, legacy_target: Target | None = None):
        self._hardware = load_hardware_model(hardware) if isinstance(hardware, str) else hardware
        self._legacy_target = legacy_target

    @property
    def hardware(self) -> HardwareModel:
        return self._hardware

    def supported_quant_encodings(self) -> frozenset[str]:
        return self.hardware.quant_encodings

    def preferred_weight_layout(self, encoding: str, op_kind: str, shape: tuple[int, ...]) -> StorageLayout:
        return StorageLayout("row_major", alignment_bytes=self.hardware.memory_hierarchy[0].alignment_bytes)

    def register_graph_rewrites(self, registry) -> None:
        """Register target-specific graph rewrites in subclasses."""

    def register_fusion_policies(self, registry) -> None:
        """Register target-specific fusion policies in subclasses."""

    def register_schedule_rules(self, registry) -> None:
        """Register target-specific scheduling rules in subclasses."""

    def cost_calibration(self) -> CostCalibration:
        return self.hardware.calibration

    def verify_ir(self, module: IRModule) -> None:
        verify_module(module)
        if self._legacy_target is not None:
            self._legacy_target.verify(module)
