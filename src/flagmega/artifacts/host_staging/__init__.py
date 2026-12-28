# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Host-staged n-gram / PLE table packaging and verification slice."""

from flagmega.artifacts.host_staging.q8_0 import snapshot_q8_0_table
from flagmega.artifacts.host_staging.staging import (
    HOST_STAGING_SCHEMA,
    HOST_STAGING_SOURCE_KIND,
    pack_host_staging,
    verify_host_staging,
    verify_host_staging_abi,
    verify_host_staging_payload,
)

__all__ = [
    "HOST_STAGING_SCHEMA",
    "HOST_STAGING_SOURCE_KIND",
    "pack_host_staging",
    "snapshot_q8_0_table",
    "verify_host_staging",
    "verify_host_staging_abi",
    "verify_host_staging_payload",
]
