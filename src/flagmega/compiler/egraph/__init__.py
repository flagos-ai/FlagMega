# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Typed equality saturation for pure FlagMega IR islands."""

from flagmega.compiler.egraph.extractor import EGraphExtractor, ExtractionResult, ForcedChoice
from flagmega.compiler.egraph.graph import EClassView, EGraph, ENode
from flagmega.compiler.egraph.matcher import find_egraph_matches
from flagmega.compiler.egraph.rewriter import (
    AlternativeSelector,
    EGraphAlternative,
    EGraphRewriter,
    EGraphSession,
    NodeCost,
    RewriteIteration,
)

__all__ = [
    "AlternativeSelector",
    "EClassView",
    "EGraph",
    "EGraphAlternative",
    "EGraphExtractor",
    "EGraphRewriter",
    "EGraphSession",
    "find_egraph_matches",
    "ENode",
    "ExtractionResult",
    "ForcedChoice",
    "NodeCost",
    "RewriteIteration",
]
