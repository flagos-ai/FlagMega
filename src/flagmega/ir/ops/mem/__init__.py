# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Explicit tiered memory bank resolution, async staging, and synchronization ops."""

from flagmega.ir.ops.mem import bank_resolve as _bank_resolve
from flagmega.ir.ops.mem import bank_stage_async as _bank_stage_async
from flagmega.ir.ops.mem import bank_wait as _bank_wait

assert _bank_resolve and _bank_stage_async and _bank_wait
