# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""AutoVectorize rules mirroring nncase's NTT rule grouping."""

from flagmega.rules.ntt.vectorize.base import VectorizeCandidate, VectorizeRule, VectorizeRuleRegistry
from flagmega.rules.ntt.vectorize.binary import VectorizeBinary
from flagmega.rules.ntt.vectorize.matmul import VectorizeMatMul
from flagmega.rules.ntt.vectorize.norm import VectorizeRMSNorm
from flagmega.rules.ntt.vectorize.norm_apply import VectorizeNormApply
from flagmega.rules.ntt.vectorize.norm_stats import VectorizeNormStats
from flagmega.rules.ntt.vectorize.policy import NttVectorizationPolicy
from flagmega.rules.ntt.vectorize.propagation import propagation_rules
from flagmega.rules.ntt.vectorize.qkv_rope_with_cache import VectorizeQKVRoPEWithCache
from flagmega.rules.ntt.vectorize.unary import VectorizeUnary

__all__ = [
    "NttVectorizationPolicy", "VectorizeBinary",
    "VectorizeCandidate", "VectorizeMatMul", "VectorizeNormApply", "VectorizeNormStats",
    "VectorizeQKVRoPEWithCache", "VectorizeRule", "VectorizeRMSNorm",
    "VectorizeRuleRegistry", "VectorizeUnary", "propagation_rules",
]
