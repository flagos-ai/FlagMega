# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Read-only weight (rdata) residency, sharing, and source-backed loading."""

from flagmega.runtime.memory.readonly.mapped import MappedReadonlyPool as MappedReadonlyPool
from flagmega.runtime.memory.readonly.mapped import common_leading_bytes as common_leading_bytes
from flagmega.runtime.memory.readonly.shared import SharedReadonlyPool as SharedReadonlyPool
from flagmega.runtime.memory.readonly.shared import readonly_fingerprints as readonly_fingerprints
from flagmega.runtime.memory.readonly.source_loader import load_source_rdata as load_source_rdata

__all__ = [
    "MappedReadonlyPool",
    "SharedReadonlyPool",
    "common_leading_bytes",
    "load_source_rdata",
    "readonly_fingerprints",
]
