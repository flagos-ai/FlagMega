# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Unified single-stage scheduled-family selection and parameter binding."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence

from flagmega.contracts.schedule_solver import ScheduleProblem
from flagmega.contracts.schedule_tuning import ScheduleTuningRule, lookup_schedule_rule
from flagmega.ir.types.dim_expr import ceil_div


def is_portable_variant(variant: str | None) -> bool:
    return variant in ("portable", "local")


def implementation_matches_hardware(impl, hardware, *, dtype=None, k: int | None = None, head_dim: int | None = None):
    req = impl.contract.get("requires_feature")
    if req is not None and (hardware is None or not hardware.supports(req)):
        return False
    supported_dtypes = impl.contract.get("supported_dtypes")
    if supported_dtypes is not None and dtype is not None:
        dtype_name = dtype.value if hasattr(dtype, "value") else str(dtype)
        if dtype_name not in supported_dtypes:
            return False
    k_align = impl.contract.get("k_alignment")
    if k_align is not None and k is not None and k % int(k_align) != 0:
        return False
    supported_dims = impl.contract.get("supported_head_dims")
    if supported_dims is not None and head_dim is not None and head_dim not in supported_dims:
        return False
    min_dim = impl.contract.get("min_head_dim")
    if min_dim is not None and head_dim is not None and head_dim < int(min_dim):
        return False
    dim_align = impl.contract.get("head_dim_alignment")
    return not (dim_align is not None and head_dim is not None and head_dim % int(dim_align) != 0)


def select_scheduled_implementation(
    hardware,
    candidates: Sequence,
    problem: ScheduleProblem,
    *,
    predicate: Callable[[object], bool] | None = None,
    allow_portable: bool = True,
):
    """Run single-stage TOML schedule lookup across legal candidates."""
    if hardware is None or not candidates:
        return None, None
    by_variant = {}
    legal: list[str] = []
    for impl in candidates:
        by_variant[impl.variant] = impl
        if is_portable_variant(impl.variant):
            if allow_portable:
                legal.append(impl.variant)
            continue
        if not implementation_matches_hardware(impl, hardware, dtype=problem.dtype, k=problem.k):
            continue
        if predicate is not None and not predicate(impl):
            continue
        legal.append(impl.variant)
    if not legal:
        return None, None
    rule = lookup_schedule_rule(hardware, problem, allowed_variants=tuple(legal))
    if rule is None or rule.variant not in by_variant:
        return None, None
    return by_variant[rule.variant], rule


def resolve_tile_from_ladder(
    extent: int,
    requested: int,
    ladder: Sequence[int] = (8, 4, 2, 1),
    *,
    min_tile: int = 1,
    require_multiple_of: int = 1,
) -> int | None:
    choices = (requested, *(int(t) for t in ladder))
    for tile in choices:
        if tile <= requested and tile >= min_tile and extent % tile == 0 and tile % require_multiple_of == 0:
            return tile
    return None


def bind_dp4a_schedule(
    impl,
    rule: ScheduleTuningRule,
    tokens,
    width: int,
    k: int,
    base_params: Mapping[str, object],
    *,
    require_full_warps: bool = False,
):
    req_tile = rule.candidate.tile_n
    num_warps = rule.candidate.num_warps
    ladder = impl.contract.get("tile_n_ladder", (8, 4, 2, 1))
    tile_n = resolve_tile_from_ladder(
        width,
        req_tile,
        ladder,
        min_tile=num_warps if require_full_warps else 1,
        require_multiple_of=num_warps if require_full_warps else 1,
    )
    if tile_n is None:
        return None
    if not require_full_warps and tile_n < num_warps and k % (512 * (num_warps // tile_n)) != 0:
        return None
    scheme = impl.contract.get("kernel_scheme")
    bound: dict[str, object] = {
        **base_params,
        **({"kernel_scheme": scheme} if scheme is not None else {}),
        "dp4a_tile_n": tile_n,
        "dp4a_num_warps": num_warps,
        "compute_num_warps": num_warps,
    }
    if rule.candidate.maxnreg is not None:
        bound["maxnreg"] = rule.candidate.maxnreg
    if (sched := rule.extra_param("dp4a_schedule")) is not None:
        bound["dp4a_schedule"] = sched
    if (simt_order := rule.extra_param("simt_k128_order")) is not None:
        bound["simt_k128_order"] = bool(simt_order)
    if (exact_div := rule.extra_param("exact_div")) is not None:
        bound["exact_div"] = bool(exact_div)
    return impl, tokens * (width // tile_n), bound


def bind_mma_schedule(
    impl,
    rule: ScheduleTuningRule,
    tokens,
    width: int,
    k: int,
    base_params: Mapping[str, object],
    *,
    extra_params: Mapping[str, object] | None = None,
):
    bm, bn, bk = rule.candidate.tile_m, rule.candidate.tile_n, rule.candidate.tile_k
    if k % bk != 0:
        return None
    scheme = impl.contract.get("kernel_scheme")
    bound: dict[str, object] = {
        **base_params,
        **({"kernel_scheme": scheme} if scheme is not None else {}),
        "mma_tile_m": bm,
        "mma_tile_n": bn,
        "mma_tile_k": bk,
        "compute_num_warps": rule.candidate.num_warps,
        "mma_num_stages": rule.candidate.num_stages,
        **(extra_params or {}),
    }
    return impl, ceil_div(tokens, bm) * -(-width // bn), bound


def bind_gemv_schedule(
    impl,
    rule: ScheduleTuningRule,
    tokens,
    width: int,
    k: int,
    base_params: Mapping[str, object],
):
    tile_n = rule.candidate.tile_n
    max_tk = int(impl.contract.get("max_tile_k", 256))
    tile_k = min(max_tk, rule.candidate.tile_k)
    if k % tile_k != 0:
        tile_k = 64 if k % 64 == 0 else 16
    scheme = impl.contract.get("kernel_scheme")
    bound: dict[str, object] = {
        **base_params,
        **({"kernel_scheme": scheme} if scheme is not None else {}),
        "gemv_tile_n": tile_n,
        "gemv_tile_k": tile_k,
        "compute_num_warps": rule.candidate.num_warps,
    }
    return impl, tokens * -(-width // tile_n), bound


def bind_flash_attention_schedule(impl, rule: ScheduleTuningRule, tokens_dim, heads: int, head_dim: int):
    bm, bn = rule.candidate.tile_m, rule.candidate.tile_n
    max_single = int(impl.contract.get("max_single_pass_head_dim", 256))
    split_tile = int(impl.contract.get("split_head_dim_tile", 128))
    split_d = head_dim > max_single
    tiles_d = -(-head_dim // split_tile) if split_d else 1
    work = ceil_div(tokens_dim, bm) * (heads * tiles_d)
    params = {
        "flash_tile_m": bm,
        "flash_tile_n": bn,
        "compute_num_warps": rule.candidate.num_warps,
        "flash_num_stages": 1 if split_d else rule.candidate.num_stages,
    }
    return impl, work, params


def bind_conv2d_schedule(impl, rule: ScheduleTuningRule, m: int, cout: int, cin: int):
    bm, bn = rule.candidate.tile_m, rule.candidate.tile_n
    bk = 32 if (rule.candidate.tile_k >= 32 and cin % 32 == 0) else 16
    work = -(-m // bm) * -(-cout // bn)
    params = {
        "conv_bm": bm,
        "conv_bn": bn,
        "conv_bk": bk,
        "conv_num_stages": rule.candidate.num_stages,
        "compute_num_warps": rule.candidate.num_warps,
    }
    return impl, work, params


__all__ = [
    "bind_conv2d_schedule",
    "bind_dp4a_schedule",
    "bind_flash_attention_schedule",
    "bind_gemv_schedule",
    "bind_mma_schedule",
    "implementation_matches_hardware",
    "is_portable_variant",
    "resolve_tile_from_ladder",
    "select_scheduled_implementation",
]
