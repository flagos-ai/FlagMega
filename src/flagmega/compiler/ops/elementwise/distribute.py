# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Distribution candidates for elementwise binary operations."""

from __future__ import annotations

from flagmega.compiler.core.passes.distributed.providers.core import TypeInferenceCandidateProvider
from flagmega.compiler.core.passes.distributed.providers.registry import register_distributed_provider


@register_distributed_provider
class BinaryCandidateProvider(TypeInferenceCandidateProvider):
    op_names = frozenset({
        "math.add",
        "math.mul",
        "math.vectorized_binary",
    })

    def __init__(self) -> None:
        super().__init__(self.op_names)


__all__ = ["BinaryCandidateProvider"]
