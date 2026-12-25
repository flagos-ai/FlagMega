# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Device HAL for the Hygon HCU pure-Triton POC target.

The HCU runs a HIP torch and FlagTree's HCU Triton backend, which reports an
aggregate spill count rather than ptxas' per-function resource fields, and
whose waves are 64 lanes wide like CDNA-class parts.  The architecture is not
pinned to a gfx id: the capability model records none yet, so a HIP build is
all the artifact asks of the device.
"""

from __future__ import annotations

from dataclasses import replace

from flagmega.errors import RuntimeContractError
from flagmega.runtime.hal.base import BaseDeviceHal


class HcuDeviceHal(BaseDeviceHal):
    platform = "hcu"
    shared_memory_limits = {"hcu": 65536}
    warp_size = 64

    def supports_target(self, target):
        return target == "hcu"

    def validate_device(self, torch, device, target):
        super().validate_device(torch, device, target)
        if getattr(torch.version, "hip", None) is None:
            raise RuntimeContractError(
                f"Artifact target {target!r} requires a ROCm/HIP torch build.")

    def build_resource_contract(self, codegen, target, **kwargs):
        return replace(super().build_resource_contract(codegen, target, **kwargs),
                       forbid_spills=False, reports_ptxas_resource_fields=False,
                       registers_per_thread_limit=256, warp_size=self.warp_size)


__all__ = ["HcuDeviceHal"]
