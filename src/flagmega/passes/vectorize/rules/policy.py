# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""FTT AutoVectorize rule registration and orchestration.

The rule set is backend-level policy parameterized by target vector width; it
is intentionally independent of a GPU vendor or architecture generation.
"""

from __future__ import annotations

from flagmega.passes.vectorize.rules.binary import VectorizeBinary
from flagmega.passes.vectorize.rules.matmul import VectorizeMatMul
from flagmega.passes.vectorize.rules.norm import VectorizeRMSNorm
from flagmega.passes.vectorize.rules.norm_apply import VectorizeNormApply
from flagmega.passes.vectorize.rules.norm_stats import VectorizeNormStats
from flagmega.passes.vectorize.rules.propagation import propagation_rules
from flagmega.passes.vectorize.rules.qkv_rope_with_cache import VectorizeQKVRoPEWithCache
from flagmega.passes.vectorize.rules.unary import VectorizeUnary
from flagmega.rules.vectorize import VectorizeRuleRegistry


class FttVectorizationPolicy:

    def __init__(
        self,
        *,
        lane_bytes: int,
        max_axes: int = 2,
    ) -> None:
        if lane_bytes <= 0:
            raise ValueError("FTT vector lane width must be positive.")
        if max_axes <= 0:
            raise ValueError("FTT vector max_axes must be positive.")
        self.lane_bytes = lane_bytes
        self.max_axes = max_axes

    @property
    def identity(self) -> str:
        """Readable rule-set identity, deliberately independent of a machine."""

        return ("ftt-auto-vectorize/v3"
                f"(lane_bytes={self.lane_bytes},max_axes={self.max_axes})")

    def register_rules(self, registry: VectorizeRuleRegistry) -> None:
        registry.add(VectorizeMatMul(
            lane_bytes=self.lane_bytes,
            max_axes=self.max_axes,
        ))
        registry.add(VectorizeRMSNorm(lane_bytes=self.lane_bytes))
        registry.add(VectorizeNormStats(lane_bytes=self.lane_bytes))
        registry.add(VectorizeNormApply(lane_bytes=self.lane_bytes))
        registry.add(VectorizeQKVRoPEWithCache())
        registry.add(VectorizeBinary(
            lane_bytes=self.lane_bytes,
            max_axes=self.max_axes,
        ))
        registry.add(VectorizeUnary(
            lane_bytes=self.lane_bytes,
            max_axes=self.max_axes,
        ))

    def register_propagation_rules(self, registry: VectorizeRuleRegistry) -> None:
        for rule in propagation_rules():
            registry.add_propagation(rule)


__all__ = ["FttVectorizationPolicy"]
