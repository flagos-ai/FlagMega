# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""FTT rules for automatic vectorization."""

from flagmega.passes.vectorize.rules.base import VectorizeCandidate, VectorizeRule, VectorizeRuleRegistry
from flagmega.passes.vectorize.rules.binary import VectorizeBinary
from flagmega.passes.vectorize.rules.matmul import VectorizeMatMul
from flagmega.passes.vectorize.rules.norm import VectorizeRMSNorm
from flagmega.passes.vectorize.rules.norm_apply import VectorizeNormApply
from flagmega.passes.vectorize.rules.norm_stats import VectorizeNormStats
from flagmega.passes.vectorize.rules.policy import FttVectorizationPolicy
from flagmega.passes.vectorize.rules.propagation import propagation_rules
from flagmega.passes.vectorize.rules.qkv_rope_with_cache import VectorizeQKVRoPEWithCache
from flagmega.passes.vectorize.rules.unary import VectorizeUnary

__all__ = [
    "FttVectorizationPolicy",
    "VectorizeBinary",
    "VectorizeCandidate",
    "VectorizeMatMul",
    "VectorizeNormApply",
    "VectorizeNormStats",
    "VectorizeQKVRoPEWithCache",
    "VectorizeRule",
    "VectorizeRMSNorm",
    "VectorizeRuleRegistry",
    "VectorizeUnary",
    "propagation_rules",
]
