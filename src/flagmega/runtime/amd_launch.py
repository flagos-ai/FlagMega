# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Compatibility exports for the HIP launch admission API."""

from flagmega.runtime.hal.amd import (
    RDNA_LDS_BYTES_PER_WGP as RDNA_LDS_BYTES_PER_WGP,
)
from flagmega.runtime.hal.amd import (
    RdnaLaunchAdmission as RdnaLaunchAdmission,
)
from flagmega.runtime.hal.amd import (
    _hip_occupancy as _hip_occupancy,
)
from flagmega.runtime.hal.amd import (
    exclusive_device_declared as exclusive_device_declared,
)
from flagmega.runtime.hal.amd import (
    rdna_resident_launch as rdna_resident_launch,
)
