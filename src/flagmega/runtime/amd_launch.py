# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Compatibility exports for the HIP launch admission API."""

from flagmega.runtime.hal.amd import (
    RDNA_LDS_BYTES_PER_WGP as RDNA_LDS_BYTES_PER_WGP,
    RdnaLaunchAdmission as RdnaLaunchAdmission,
    exclusive_device_declared as exclusive_device_declared,
    rdna_resident_launch as rdna_resident_launch,
    _hip_occupancy as _hip_occupancy,
)
