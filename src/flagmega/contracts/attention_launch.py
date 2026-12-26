# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Grouped-query decode launch records."""

from dataclasses import dataclass


@dataclass(frozen=True)
class MultiRowDecodeConfig:
    heads_per_cta: int
    rows_per_cta: int
    num_warps: int
    kv_unroll: int
    num_stages: int = 1
    issue_v_with_k: bool = False
    q_in_bf16: bool = True
    maxnreg: int | None = None
    clamped_tiles: bool = False

    @property
    def block_n(self):
        return self.num_warps * self.kv_unroll
