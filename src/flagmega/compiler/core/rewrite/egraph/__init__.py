# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Typed equality saturation for pure FlagMega IR islands."""

from flagmega.compiler.core.rewrite.egraph.extractor import EGraphExtractor, ExtractionResult, ForcedChoice
from flagmega.compiler.core.rewrite.egraph.graph import EClassView, EGraph, ENode
from flagmega.compiler.core.rewrite.egraph.matcher import find_egraph_matches
from flagmega.compiler.core.rewrite.egraph.rewriter import (
    AlternativeSelector,
    EGraphAlternative,
    EGraphRewriter,
    EGraphSession,
    NodeCost,
    RewriteIteration,
)
from flagmega.compiler.core.rewrite.egraph.schedule_cost import (
    NodeScheduleCost,
    NodeScheduleCostFn,
    ScheduleHardwareBudget,
    default_hardware_schedule_cost,
)

__all__ = [
    "AlternativeSelector",
    "EClassView",
    "EGraph",
    "EGraphAlternative",
    "EGraphExtractor",
    "EGraphRewriter",
    "EGraphSession",
    "ENode",
    "ExtractionResult",
    "ForcedChoice",
    "NodeCost",
    "NodeScheduleCost",
    "NodeScheduleCostFn",
    "RewriteIteration",
    "ScheduleHardwareBudget",
    "default_hardware_schedule_cost",
    "find_egraph_matches",
]
