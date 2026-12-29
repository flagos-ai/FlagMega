# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Quantized operator catalog-loader and cost-model hooks."""

from __future__ import annotations

from flagmega.compiler.core.codegen.triton.cost_hooks import FamilyCostHooks, register_family_cost_hooks
from flagmega.compiler.core.codegen.triton.families.legacy_workload import CostContext, matmul_family_workload
from flagmega.compiler.core.codegen.triton.families.selection.loader import register_platform_templated_variant

register_platform_templated_variant("block_fp8", "mma")
register_platform_templated_variant("matmul_glu", "mma")


def _gated_block_fp8_cycles(*, params, mem, warps, compute, dp4a, tile, **_):
    if not dp4a:
        return mem, compute
    if warps > tile:
        compute *= warps / tile
        mem *= warps / tile
    if params.get("iq4_int8_dp4a"):
        compute *= 0.75
    if warps > 16:
        mem *= warps / 16
        compute *= warps / 16
    return mem, compute


def _prefer_block_fp8(*, preferences, context, **_):
    if isinstance(context, CostContext) and not context.node.attrs.get("weight_encoding"):
        return min(preferences)[-1]
    return None


def _prefer_priority_in_cost_context(*, preferences, context, **_):
    if isinstance(context, CostContext):
        return min(preferences)[-1]
    return None


register_family_cost_hooks(
    "block_fp8",
    hooks=FamilyCostHooks(
        workload=lambda **kw: matmul_family_workload(
            kw["family"], kw["inputs"], kw["shape"], kw["attrs"],
            kw["rows"], kw["read_bytes"], kw["write_bytes"], kw["width"],
        ),
        tensor_macs_scale=lambda *, mma_v3, **_: 2.0 if mma_v3 else 1.0,
        prefer_priority_candidate=_prefer_block_fp8,
    ),
)
register_family_cost_hooks(
    "matmul_glu",
    hooks=FamilyCostHooks(prefer_priority_candidate=_prefer_priority_in_cost_context),
)
register_family_cost_hooks(
    "gated_block_fp8",
    hooks=FamilyCostHooks(
        workload=lambda **kw: matmul_family_workload(
            kw["family"], kw["inputs"], kw["shape"], kw["attrs"],
            kw["rows"], kw["read_bytes"], kw["write_bytes"], kw["width"],
        ),
        cycle_adjust=_gated_block_fp8_cycles,
    ),
)
register_family_cost_hooks(
    "swiglu_block_scaled_matmul",
    hooks=FamilyCostHooks(
        workload=lambda **kw: matmul_family_workload(
            kw["family"], kw["inputs"], kw["shape"], kw["attrs"],
            kw["rows"], kw["read_bytes"], kw["write_bytes"], kw["width"],
            dual_projection=True,
        ),
    ),
)
register_family_cost_hooks(
    "partitioned_block_scaled_linear",
    hooks=FamilyCostHooks(
        workload=lambda **kw: matmul_family_workload(
            kw["family"], kw["inputs"], kw["shape"], kw["attrs"],
            kw["rows"], kw["read_bytes"], kw["write_bytes"], kw["width"],
        ),
    ),
)
