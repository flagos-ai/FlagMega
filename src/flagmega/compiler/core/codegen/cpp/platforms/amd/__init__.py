# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""AMD RDNA C++ HIP codegen platform support."""

from flagmega.compiler.core.codegen.cpp.platforms.amd.package import (
    AMD_BLOCK_THREADS as AMD_BLOCK_THREADS,
)
from flagmega.compiler.core.codegen.cpp.platforms.amd.package import (
    LDS_ARENA_BYTES as LDS_ARENA_BYTES,
)
from flagmega.compiler.core.codegen.cpp.platforms.amd.package import (
    LDS_ARENA_DECLARATION as LDS_ARENA_DECLARATION,
)
from flagmega.compiler.core.codegen.cpp.platforms.amd.package import (
    PREFETCH_BYTES as PREFETCH_BYTES,
)
from flagmega.compiler.core.codegen.cpp.platforms.amd.package import (
    SPLIT_QUANTIZATION_ROWS as SPLIT_QUANTIZATION_ROWS,
)
from flagmega.compiler.core.codegen.cpp.platforms.amd.package import (
    amd_compute_capability as amd_compute_capability,
)
from flagmega.compiler.core.codegen.cpp.platforms.amd.package import (
    configure_amd_entry as configure_amd_entry,
)
from flagmega.compiler.core.codegen.cpp.platforms.amd.source import (
    fold_layer_calls as fold_layer_calls,
)
from flagmega.compiler.core.codegen.cpp.platforms.amd.source import (
    share_kernel_bodies as share_kernel_bodies,
)

__all__ = [
    "AMD_BLOCK_THREADS",
    "LDS_ARENA_BYTES",
    "LDS_ARENA_DECLARATION",
    "PREFETCH_BYTES",
    "SPLIT_QUANTIZATION_ROWS",
    "amd_compute_capability",
    "configure_amd_entry",
    "fold_layer_calls",
    "share_kernel_bodies",
]
