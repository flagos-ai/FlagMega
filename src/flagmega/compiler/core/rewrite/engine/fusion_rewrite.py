# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Rewrite a fusion as its own dataflow graph."""

from collections.abc import Sequence

from flagmega.compiler.core.rewrite.engine.core import RewriteRule
from flagmega.compiler.core.rewrite.engine.rewriter import DataflowRewriter
from flagmega.ir.fusion.model import Fusion


def rewrite_fusion(fusion: Fusion, rules: Sequence[RewriteRule]) -> Fusion:
    result = DataflowRewriter(rules).rewrite(fusion.as_module())
    return Fusion(fusion.name, result.nodes, result.functions[0].outputs[0])
