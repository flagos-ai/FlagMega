# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""First-class high-level IR fusion rules and E-graph cost model."""

from flagmega.compiler.rules.neutral.fusion.fuse_egraph_regions import (
    egraph_fusion_rules as egraph_fusion_rules,
)
from flagmega.compiler.rules.neutral.fusion.fuse_egraph_regions import (
    fusion_node_cost as fusion_node_cost,
)
from flagmega.compiler.rules.neutral.fusion.fuse_quantized_activations import (
    form_quantized_activation_regions as form_quantized_activation_regions,
)
from flagmega.compiler.rules.neutral.fusion.fuse_structured_regions import (
    form_structured_fused_regions as form_structured_fused_regions,
)

__all__ = [
    "egraph_fusion_rules",
    "form_quantized_activation_regions",
    "form_structured_fused_regions",
    "fusion_node_cost",
]
