# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Reference evaluation for sampling operators."""

from __future__ import annotations

from flagmega.compiler.core.evaluator.providers.registry import register_evaluator
from flagmega.ir.ops.nn.sampling.greedy_sample import _torch


@register_evaluator("nn.greedy_sample")
def evaluate_greedy_sample(cls, node, arguments, context):
    del node, context
    return cls.logits.read(arguments).argmax(dim=-1).to(dtype=_torch().int32)
