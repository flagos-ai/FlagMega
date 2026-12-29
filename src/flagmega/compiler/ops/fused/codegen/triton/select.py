# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Registry-driven Triton candidate dispatch for builtin.fused_region nodes."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING

from flagmega.compiler.core.codegen.triton.families.bindings.common import _next_power_of_two
from flagmega.compiler.core.codegen.triton.families.selection.core import register_triton_candidate_provider
from flagmega.ir import Node, TupleType, logical_type
from flagmega.ir.types.dim_expr import ceil_div

if TYPE_CHECKING:
    from flagmega.compiler.core.codegen.triton.families.selection.core import (
        TritonCandidateContext,
        TritonCandidateProposal,
    )

FusedRegionProvider = Callable[[Node, "TritonCandidateContext", Mapping[str, object]], "TritonCandidateProposal | None"]
_FUSED_REGION_PROVIDERS: dict[str, FusedRegionProvider] = {}


def register_fused_region_provider(*fusion_kinds: str):
    """Register a Triton candidate provider for one or more ``builtin.fused_region`` kinds."""
    if not fusion_kinds or any(not isinstance(kind, str) or not kind for kind in fusion_kinds):
        raise ValueError("register_fused_region_provider requires non-empty fusion_kind names.")

    def _decorator(provider: FusedRegionProvider) -> FusedRegionProvider:
        for kind in fusion_kinds:
            existing = _FUSED_REGION_PROVIDERS.get(kind)
            if existing is not None and existing is not provider:
                raise ValueError(f"Fused region provider for {kind!r} is already registered.")
            _FUSED_REGION_PROVIDERS[kind] = provider
        return provider

    return _decorator


def propose_row_region(
    node: Node, context: TritonCandidateContext, family: str, *, tuple_out: bool = False,
) -> TritonCandidateProposal | None:
    """Propose a row-parallel portable fused kernel."""
    from flagmega.compiler.core.codegen.triton.families.selection.core import propose_ragged

    impls = context.implementations(family, node=node)
    if not impls or (tuple_out and not isinstance(node.type, TupleType)):
        return None
    out_t = logical_type(node.type.fields[0]) if tuple_out else logical_type(node.type)
    return propose_ragged(node, context, family, out_t.shape[0], implementations=(impls[0],))


def propose_tiled_region(
    node: Node, context: TritonCandidateContext, family: str, max_tile: int,
) -> TritonCandidateProposal | None:
    """Propose a 2D row-tiled portable fused kernel."""
    from flagmega.compiler.core.codegen.triton.families.selection.core import propose_ragged

    impls = context.implementations(family, node=node)
    if not impls:
        return None
    out_t = logical_type(node.type)
    tokens, width_dim = out_t.shape[0], out_t.shape[1]
    width = width_dim.fixed_value
    tile_n = min(max_tile, _next_power_of_two(width))
    return propose_ragged(
        node, context, family, tokens * ceil_div(width, tile_n),
        implementations=(impls[0],), semantic_parameters={"tile_n": tile_n},
    )


@register_triton_candidate_provider
class FusedRegionCandidateProvider:
    """Dispatch verified high-level ``builtin.fused_region`` nodes to registered providers."""

    op_names = frozenset({"builtin.fused_region"})

    def propose(self, node: Node, context: TritonCandidateContext) -> TritonCandidateProposal | None:
        hint = node.attrs.get("schedule_hint")
        if not isinstance(hint, Mapping):
            return None
        kind = hint.get("fusion_kind")
        provider = _FUSED_REGION_PROVIDERS.get(str(kind)) if isinstance(kind, str) else None
        return None if provider is None else provider(node, context, hint)


__all__ = [
    "FusedRegionCandidateProvider",
    "propose_row_region",
    "propose_tiled_region",
    "register_fused_region_provider",
]
