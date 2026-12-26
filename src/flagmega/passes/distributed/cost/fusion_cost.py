# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Joint costs for private candidate regions realized by ordinary graph rules."""

from dataclasses import dataclass


@dataclass(frozen=True)
class CandidateFusion:
    members: tuple[tuple[str, int], ...]
    operation: str
    operation_cost: int
    standalone_cost: int
    invocation_count: int
