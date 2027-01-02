# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Device admission and static properties for the synchronous Canaan K230."""

from flagmega.errors import RuntimeContractError
from flagmega.runtime.hal.base import BaseDeviceHal, DeviceProperties


class CanaanDeviceHal(BaseDeviceHal):
    platform = "canaan"
    device_type = "k230"
    shared_memory_limits = {"k230": 0}
    warp_size = 1
    is_unified_memory = True

    def validate_device(self, torch, device, target):
        self.validate_target_device(device, target)

    def validate_target_device(self, device, target):
        if not self.supports_target(target):
            raise RuntimeContractError(f"Device {device} requires a K230 artifact.")
        if device not in ("k230", "k230:0"):
            raise RuntimeContractError("K230 packages require device k230 or k230:0.")

    def query_device_properties(self, device, target):
        self.validate_target_device(device, target)
        return DeviceProperties(
            platform=self.platform,
            device_index=0,
            sm_count=1,
            warp_size=self.warp_size,
            compute_capability=None,
            max_shared_memory_bytes=self.shared_memory_limits[target],
            max_threads_per_sm=1,
            max_blocks_per_sm=1,
            joint_warpgroup_warps=1,
        )

    def supports_triton_step_graph(self, device=None) -> bool:
        return False

    def supports_device_graph(self, device=None) -> bool:
        return False
