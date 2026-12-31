# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Contract-driven schedule binding for matmul and quantized-matmul Triton variants."""

from __future__ import annotations

from collections.abc import Mapping

from flagmega.compiler.core.codegen.triton.families.selection.dispatch import (
    apply_rule_launch_options,
    resolve_tile_from_ladder,
)
from flagmega.contracts.schedule_tuning import ScheduleTuningRule
from flagmega.contracts.tir_backend import default_tir_backend
from flagmega.ir.types.dim_expr import ceil_div


def _record_schedule_signature(
    bound: dict[str, object],
    *,
    tile_n: int | None = None,
    tile_k: int | None = None,
    num_warps: int | None = None,
    maxnreg: int | None = None,
) -> None:
    bound["_schedule_signature"] = {
        "tile_n": tile_n,
        "tile_k": tile_k,
        "num_warps": num_warps,
        "maxnreg": maxnreg,
    }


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
    contract = impl.contract
    req_tile = rule.candidate.tile_n
    num_warps = rule.candidate.num_warps
    ladder = contract.get("tile_n_ladder", (8, 4, 2, 1))
    tile_n = resolve_tile_from_ladder(
        width,
        req_tile,
        ladder,
        min_tile=num_warps if require_full_warps else 1,
        require_multiple_of=num_warps if require_full_warps else 1,
    )
    if tile_n is None:
        return None
    subwarp_k_align = int(contract.get("subwarp_k_alignment", 512))
    if not require_full_warps and tile_n < num_warps and k % (subwarp_k_align * (num_warps // tile_n)) != 0:
        return None
    scheme = contract.get("kernel_scheme")
    rows_range = contract.get("static_rows_range")
    static_rows = (
        tokens.fixed_value
        if (
            rows_range is not None
            and len(rows_range) == 2
            and tokens.is_fixed
            and int(rows_range[0]) <= tokens.fixed_value <= int(rows_range[1])
        )
        else None
    )
    bound: dict[str, object] = {
        **base_params,
        **({"kernel_scheme": scheme} if scheme is not None else {}),
        **({"static_rows": static_rows} if static_rows is not None else {}),
        "dp4a_tile_n": tile_n,
        "dp4a_num_warps": num_warps,
        "compute_num_warps": num_warps,
    }
    if rule.candidate.maxnreg is not None:
        bound["maxnreg"] = rule.candidate.maxnreg
    for key in contract.get("bind_extra_params", ()):
        if (value := rule.extra_param(key)) is not None:
            bound[key] = value
    apply_rule_launch_options(rule, bound)
    _record_schedule_signature(
        bound,
        tile_n=tile_n,
        tile_k=rule.candidate.tile_k,
        num_warps=num_warps,
        maxnreg=rule.candidate.maxnreg,
    )
    work = (width // tile_n) if static_rows is not None else tokens * (width // tile_n)
    return impl, work, bound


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
    apply_rule_launch_options(rule, bound)
    _record_schedule_signature(
        bound,
        tile_n=bn,
        tile_k=bk,
        num_warps=rule.candidate.num_warps,
        maxnreg=rule.candidate.maxnreg,
    )
    return impl, ceil_div(tokens, bm) * -(-width // bn), bound


def bind_gemv_schedule(
    impl,
    rule: ScheduleTuningRule,
    tokens,
    width: int,
    k: int,
    base_params: Mapping[str, object],
):
    contract = impl.contract
    tile_n = rule.candidate.tile_n
    max_tk = int(contract.get("max_tile_k", 256))
    requested_tk = min(max_tk, rule.candidate.tile_k)
    ladder = contract.get("tile_k_ladder", (64, 16))
    tile_k = resolve_tile_from_ladder(k, requested_tk, ladder)
    if tile_k is None:
        tile_k = int(ladder[-1]) if ladder else requested_tk
    scheme = contract.get("kernel_scheme")
    bound: dict[str, object] = {
        **base_params,
        **({"kernel_scheme": scheme} if scheme is not None else {}),
        "gemv_tile_n": tile_n,
        "gemv_tile_k": tile_k,
        "compute_num_warps": rule.candidate.num_warps,
    }
    apply_rule_launch_options(rule, bound)
    _record_schedule_signature(
        bound,
        tile_n=tile_n,
        tile_k=tile_k,
        num_warps=rule.candidate.num_warps,
        maxnreg=rule.candidate.maxnreg,
    )
    return impl, tokens * -(-width // tile_n), bound


def bind_planar_q4_schedule(
    impl,
    rule: ScheduleTuningRule,
    tokens,
    width: int,
    k: int,
    base_params: Mapping[str, object],
    *,
    target=None,
):
    capability = getattr(target, "capability", None)
    vector_cores = getattr(capability, "vector_core_num", None)
    if vector_cores is None:
        return None
    hardware = getattr(target, "hardware", None)
    planar = default_tir_backend().launch_geometries(
        "planar-q4-projection",
        width,
        k,
        vector_cores,
        hardware=hardware,
        planar_layout=base_params.get("planar_layout"),
        planar_tile_n=base_params.get("planar_tile_n"),
        default_tile_n=rule.candidate.tile_n,
    )
    if not planar:
        return None
    tile_n = int(planar["planar_q4_tile_n"])
    tile_k = int(planar["planar_q4_tile_k"])
    scheme = impl.contract.get("kernel_scheme")
    bound: dict[str, object] = {
        **base_params,
        **({"kernel_scheme": scheme} if scheme is not None else {}),
        **planar,
        "tile_n": tile_n,
        "tile_k": tile_k,
        "compute_num_warps": rule.candidate.num_warps,
    }
    apply_rule_launch_options(rule, bound)
    _record_schedule_signature(
        bound,
        tile_n=tile_n,
        tile_k=tile_k,
        num_warps=rule.candidate.num_warps,
        maxnreg=rule.candidate.maxnreg,
    )
    return impl, tokens * -(-width // tile_n), bound


__all__ = [
    "bind_dp4a_schedule",
    "bind_gemv_schedule",
    "bind_mma_schedule",
    "bind_planar_q4_schedule",
]
