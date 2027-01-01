# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Contract-driven schedule binding for attention Triton variants."""

from __future__ import annotations

from flagmega.compiler.core.codegen.triton.families.selection.dispatch import apply_rule_launch_options
from flagmega.contracts.schedule_tuning import ScheduleTuningRule
from flagmega.ir.types.dim_expr import ceil_div


def bind_flash_attention_schedule(impl, rule: ScheduleTuningRule, tokens_dim, heads: int, head_dim: int):
    bm, bn = rule.candidate.tile_m, rule.candidate.tile_n
    max_single = int(impl.contract.get("max_single_pass_head_dim", 256))
    split_tile = int(impl.contract.get("split_head_dim_tile", 128))
    split_stages = int(impl.contract.get("split_head_dim_stages", 1))
    split_d = head_dim > max_single
    tiles_d = -(-head_dim // split_tile) if split_d else 1
    work = ceil_div(tokens_dim, bm) * (heads * tiles_d)
    params: dict[str, object] = {
        "flash_tile_m": bm,
        "flash_tile_n": bn,
        "compute_num_warps": rule.candidate.num_warps,
        "flash_num_stages": split_stages if split_d else rule.candidate.num_stages,
        "_schedule_signature": {
            "tile_n": bn,
            "tile_k": rule.candidate.tile_k,
            "num_warps": rule.candidate.num_warps,
            "maxnreg": rule.candidate.maxnreg,
        },
    }
    apply_rule_launch_options(rule, params)
    return impl, work, params


def bind_prefix_split_schedule(impl, query, key, *, static_seq: bool, causal: bool):
    """Bind the fixed two-phase BF16 ring schedule when all rows fit one MMA tile."""
    splits = int(impl.contract.get("prefix_splits", 0))
    if not splits or not static_seq or causal or query.shape[2].fixed_value != 256:
        return None
    q_tokens, q_heads = (dim.fixed_value for dim in query.shape[:2])
    kv_tokens, kv_heads = (dim.fixed_value for dim in key.shape[:2])
    if not (0 < q_tokens <= 16 and 0 < kv_tokens <= 64 and kv_heads > 0
            and q_heads % kv_heads == 0 and q_tokens * (q_heads // kv_heads) <= 64):
        return None
    return {"sdpa_dispatch": "prefix_split", "prefix_splits": splits, "compute_num_warps": 4}


def resolve_sdpa_dispatch(
    impl, params: dict[str, object], *, dtype, head_dim: int,
    static_seq: bool, has_prefix: bool, has_prefix_bounds: bool, causal: bool, precision: str,
) -> str:
    """Resolve the concrete Flash SDPA kernel dispatch mode from contract and IR precision."""
    from flagmega.ir import DType

    if dtype != DType.BFLOAT16 or not static_seq:
        return "generic"
    tile_m = int(params.get("flash_tile_m", params.get("tile_m", 32)))
    tile_n = int(params.get("flash_tile_n", params.get("tile_n", 64)))
    num_warps = int(params.get("compute_num_warps", 4))
    max_head_tile = int(params.get("max_head_tile", impl.contract.get("max_single_pass_head_dim", 256)))
    if num_warps != 4 or tile_m < 64:
        return "generic"
    fp8_dims = tuple(impl.contract.get("fp8_head_dims", ()))
    if precision == "fp8" and not has_prefix and not causal and head_dim in fp8_dims and tile_n >= 64:
        return "fp8_d256"
    if head_dim > max_head_tile or tile_n < 32:
        return "generic"
    if not has_prefix_bounds and head_dim in (64, 128):
        return "async"
    if not has_prefix and 64 < head_dim < 128 and head_dim % 8 == 0:
        return "split"
    return "generic"


__all__ = ["bind_flash_attention_schedule", "bind_prefix_split_schedule", "resolve_sdpa_dispatch"]
