# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""SpacemiT K3 CPU device validation and host execution contract."""

from __future__ import annotations

import os

from flagmega.errors import RuntimeContractError
from flagmega.runtime.hal.base import BaseDeviceHal, DeviceProperties


class SpacemitDeviceHal(BaseDeviceHal):
    platform = "spacemit"
    shared_memory_limits = {"spacemit-k3": 0}
    warp_size = 1

    def validate_device(self, torch, device, target):
        try:
            resolved = torch.device(device)
        except (TypeError, ValueError, RuntimeError) as error:
            raise RuntimeContractError(
                f"Executable target {target!r} requires a CPU device, got {device!r}."
            ) from error
        if resolved.type != "cpu":
            raise RuntimeContractError(
                f"Executable target {target!r} requires a CPU device, got {device!r}."
            )
        if not self.supports_target(target):
            raise RuntimeContractError(f"Unsupported executable FlagMega target {target!r}.")

    def query_device_properties(self, device, target):
        return DeviceProperties(
            platform=self.platform,
            device_index=0,
            sm_count=max(1, os.cpu_count() or 1),
            warp_size=self.warp_size,
            compute_capability=None,
            max_shared_memory_bytes=0,
            max_threads_per_sm=1,
            max_blocks_per_sm=1,
        )

    def supports_triton_step_graph(self, device) -> bool:
        return False
