# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""TsingMicro TX81 source-root policy and runtime materialization."""

from flagmega.abi.platforms.tsingmicro.typed_pool_views import (
    collect_source_roots,
    materialize_source_roots,
)

POOL_FUNCTION_ARGUMENTS = False

__all__ = ["POOL_FUNCTION_ARGUMENTS", "collect_source_roots", "materialize_source_roots"]
