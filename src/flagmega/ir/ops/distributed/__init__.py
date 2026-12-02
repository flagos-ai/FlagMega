# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Explicit distributed op registration."""

from flagmega.ir.ops.distributed.boxing import Boxing
from flagmega.ir.ops.distributed.force_boxing import ForceBoxing
from flagmega.ir.ops.distributed.materialize_local_shards import (
    MaterializeLocalShards,
)
from flagmega.ir.ops.distributed.sharded_view import ShardedView

__all__ = [
    "Boxing",
    "ForceBoxing",
    "MaterializeLocalShards",
    "ShardedView",
]
