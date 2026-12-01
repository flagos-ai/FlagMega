# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""FTT rules for automatic vectorization."""

from flagmega.rules.ftt.vectorize.base import VectorizeCandidate, VectorizeRule, VectorizeRuleRegistry
from flagmega.rules.ftt.vectorize.binary import VectorizeBinary
from flagmega.rules.ftt.vectorize.matmul import VectorizeMatMul
from flagmega.rules.ftt.vectorize.norm import VectorizeRMSNorm
from flagmega.rules.ftt.vectorize.norm_apply import VectorizeNormApply
from flagmega.rules.ftt.vectorize.norm_stats import VectorizeNormStats
from flagmega.rules.ftt.vectorize.policy import FttVectorizationPolicy
from flagmega.rules.ftt.vectorize.propagation import propagation_rules
from flagmega.rules.ftt.vectorize.qkv_rope_with_cache import VectorizeQKVRoPEWithCache
from flagmega.rules.ftt.vectorize.unary import VectorizeUnary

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
