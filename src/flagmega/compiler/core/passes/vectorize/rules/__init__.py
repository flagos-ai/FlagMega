# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""FTT rules for automatic vectorization."""

from flagmega.compiler.core.passes.vectorize.rules.base import VectorizeCandidate, VectorizeRule, VectorizeRuleRegistry
from flagmega.compiler.core.passes.vectorize.rules.binary import VectorizeBinary
from flagmega.compiler.core.passes.vectorize.rules.policy import FttVectorizationPolicy
from flagmega.compiler.core.passes.vectorize.rules.unary import VectorizeUnary

__all__ = [
    'FttVectorizationPolicy',
    'VectorizeBinary',
    'VectorizeCandidate',
    'VectorizeRule',
    'VectorizeRuleRegistry',
    'VectorizeUnary',
]
