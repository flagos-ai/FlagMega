# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Reference handlers for moe operations."""

from __future__ import annotations


def evaluate_routed_experts(cls, node, arguments, context):
    from flagmega.evaluator.math_ref.quantized.routed_experts import evaluate
    return evaluate(node, arguments, context)


HANDLERS = dict.fromkeys(
    ("nn.routed_experts_hidden_q8", "nn.routed_experts_gather", "nn.routed_experts_gate_up",
     "nn.routed_experts_swiglu_q8", "nn.routed_experts_down", "nn.routed_experts_combine"),
    evaluate_routed_experts,
)
