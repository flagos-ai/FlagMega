# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Reference evaluation for embedding operators."""

from __future__ import annotations

from flagmega.compiler.core.evaluator.providers.registry import register_evaluator
from flagmega.ir.ops.nn.embedding.token_embedding import embedding


@register_evaluator("nn.embedding")
def evaluate_embedding(cls, node, arguments, context):
    return embedding(
        cls.indices.read(arguments),
        cls.weight.read(arguments),
        padding_idx=cls.padding_idx.read(arguments, node.attrs),
        weight_encoding=node.attrs.get("weight_encoding"), output_lanes=node.attrs.get("output_lanes", ()),
        output_data_type=node.attrs.get("output_data_type"),
    )
