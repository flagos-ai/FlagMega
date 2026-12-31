# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Local, stateless FlagMega rewrite engine and generic algebraic rules."""

from flagmega.compiler.core.rewrite.engine.core import (
    RewriteEffectPolicy,
    RewriteRedirect,
    RewriteResult,
    RewriteRule,
    RuleRegistry,
)
from flagmega.compiler.core.rewrite.engine.fusion_rewrite import rewrite_fusion
from flagmega.compiler.core.rewrite.engine.rewriter import DataflowRewriter
from flagmega.ir.fusion.model import register_fusion_rewriter

register_fusion_rewriter(rewrite_fusion)

__all__ = [
    "DataflowRewriter",
    "RewriteEffectPolicy",
    "RewriteRedirect",
    "RewriteResult",
    "RewriteRule",
    "RuleRegistry",
]
