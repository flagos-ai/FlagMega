# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Compose decoder architectures from attention and feed-forward blocks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from flagmega.compiler.core.importer.blocks.norm import rms_norm
from flagmega.compiler.core.importer.blocks.residual import residual_add
from flagmega.ir import IRBuilder, Node


class AttentionBlock(Protocol):
    def __call__(self, *, value: Node, state: Node) -> tuple[Node, Node]: ...


class FeedForwardBlock(Protocol):
    def __call__(self, value: Node, /) -> Node: ...


@dataclass(frozen=True)
class ArchitectureSpec:
    """A pre-norm decoder with a stateful mixer and a feed-forward projection."""

    attention: AttentionBlock
    feed_forward: FeedForwardBlock
    epsilon: float

    def build_layer(
        self, builder: IRBuilder, value: Node, state: Node, input_scale: Node, post_attention_scale: Node, *, name: str,
    ) -> tuple[Node, Node]:
        hidden_type = value.type
        normalized = rms_norm(
            builder, value, input_scale, hidden_type, epsilon=self.epsilon, name=f"{name}_input_norm",
        )
        attention, updated = self.attention(value=normalized, state=state)
        residual = residual_add(builder, value, attention, hidden_type, name=f"{name}_after_attention")
        normalized = rms_norm(
            builder, residual, post_attention_scale, hidden_type,
            epsilon=self.epsilon, name=f"{name}_post_attention_norm",
        )
        delta = self.feed_forward(normalized)
        return residual_add(builder, residual, delta, hidden_type, name=f"{name}_output"), updated
