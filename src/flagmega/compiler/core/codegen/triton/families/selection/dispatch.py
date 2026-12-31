# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Unified single-stage scheduled-family selection and parameter binding."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence

from flagmega.contracts.schedule_solver import ScheduleProblem
from flagmega.contracts.schedule_tuning import (
    ScheduleTuningRule,
    lookup_schedule_rule,
    lookup_schedule_rule_with_source,
)

_OP_KIND_REGISTRY: dict[str, str] = {}
_FUSION_ROLE_ATTRS: dict[str, str] = {}
_PARAM_ALIASES: dict[str, list[str]] = {
    "tile_n": ["tile_n"],
    "tile_k": ["block_k", "tile_k"],
    "num_warps": ["compute_num_warps", "num_warps"],
}


def register_schedule_op_kind(op_names: Iterable[str], op_kind: str) -> None:
    """Register concrete IR op names that map to a declarative schedule ``op_kind``."""
    for name in op_names:
        _OP_KIND_REGISTRY[name] = op_kind


def register_schedule_fusion_role(attr_key: str, fusion_role: str) -> None:
    """Register a boolean node attribute that implies a schedule ``fusion_role``."""
    _FUSION_ROLE_ATTRS[attr_key] = fusion_role


def register_schedule_param_aliases(
    *,
    tile_n: Iterable[str] = (),
    tile_k: Iterable[str] = (),
    num_warps: Iterable[str] = (),
) -> None:
    """Register legacy candidate parameter key aliases for schedule-rule scoring."""
    for canonical, aliases in (("tile_n", tile_n), ("tile_k", tile_k), ("num_warps", num_warps)):
        bucket = _PARAM_ALIASES[canonical]
        for key in aliases:
            if key not in bucket:
                bucket.append(key)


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


def apply_rule_launch_options(rule: ScheduleTuningRule, bound: dict[str, object]) -> dict[str, object]:
    """Bind schedule-rule launch knobs (maxnreg, split_k, cluster_size, persistent blocks) onto parameters."""
    candidate = rule.candidate
    if candidate.maxnreg is not None and "maxnreg" not in bound:
        bound["maxnreg"] = candidate.maxnreg
    if candidate.split_k != 1 and "split_k" not in bound:
        bound["split_k"] = candidate.split_k
    if candidate.cluster_size != 1:
        bound["cluster_size"] = candidate.cluster_size
    if candidate.program_kind is not None:
        bound["program_kind"] = candidate.program_kind
    if candidate.num_blocks is not None:
        bound["num_blocks"] = candidate.num_blocks
    if candidate.ctas_per_sm is not None:
        bound["ctas_per_sm"] = candidate.ctas_per_sm
    bound["_schedule_configured"] = True
    return bound


def _ensure_schedule_hooks_loaded() -> None:
    from . import ensure_triton_candidate_providers_loaded

    ensure_triton_candidate_providers_loaded()


def _problem_from_cost_context(context, family: str, workload) -> ScheduleProblem | None:
    node = getattr(context, "node", None)
    if node is None:
        return None
    _ensure_schedule_hooks_loaded()
    from flagmega.ir import DType, QuantizedTensorType, logical_type

    op_kind = _OP_KIND_REGISTRY.get(node.op, family)
    inputs = tuple(context.module.node_map[name].type for name in node.inputs)
    dtype = DType.FLOAT32
    activation_encoding = None
    if inputs:
        if isinstance(inputs[0], QuantizedTensorType):
            dtype = inputs[0].logical_dtype
            activation_encoding = inputs[0].encoding.name
        else:
            first_dtype = getattr(logical_type(inputs[0]), "dtype", None)
            if first_dtype is not None:
                dtype = first_dtype
    weight_encoding = node.attrs.get("weight_encoding")
    if weight_encoding is None and len(inputs) > 1 and isinstance(inputs[1], QuantizedTensorType):
        weight_encoding = inputs[1].encoding.name
    fusion_role = node.attrs.get("fusion_role")
    if fusion_role is None:
        for attr_key, role in _FUSION_ROLE_ATTRS.items():
            if node.attrs.get(attr_key):
                fusion_role = role
                break
    return ScheduleProblem(
        op_kind,
        m=max(1, workload.rows),
        n=max(1, workload.width),
        k=max(1, workload.reduction),
        dtype=dtype,
        weight_encoding=weight_encoding,
        activation_encoding=activation_encoding,
        fusion_role=fusion_role,
    )


def _lookup_param(params, canonical: str):
    sig = params.get("_schedule_signature")
    if isinstance(sig, Mapping) and canonical in sig:
        return sig[canonical]
    for key in _PARAM_ALIASES[canonical]:
        if key in params:
            return params[key]
    return None


def _rule_parameter_match_score(candidate, rule: ScheduleTuningRule) -> tuple[int, int, int, int]:
    _ensure_schedule_hooks_loaded()
    params = candidate.parameters
    c = rule.candidate
    tile_n = _lookup_param(params, "tile_n")
    tile_k = _lookup_param(params, "tile_k")
    warps = _lookup_param(params, "num_warps")
    sig = params.get("_schedule_signature")
    maxnreg = sig.get("maxnreg") if isinstance(sig, Mapping) and "maxnreg" in sig else params.get("maxnreg")
    return (
        int(tile_n == c.tile_n),
        int(tile_k == c.tile_k),
        int(warps == c.num_warps),
        int(c.maxnreg is not None and maxnreg == c.maxnreg),
    )


def select_configured_candidates(
    model,
    family: str,
    available: Sequence[str],
    context,
    workload,
) -> tuple[tuple[str, ...], str | None]:
    """Apply strict config-first filtering (Tier 2 external > Tier 3 built-in).

    Returns ``(matching_ids, source)`` where ``matching_ids`` is empty when no
    declarative schedule rule matched this selection point.
    """
    hardware = getattr(getattr(context, "target", None), "hardware", None)
    if hardware is None or getattr(context, "node", None) is None:
        return (), None
    feasible = [
        (candidate, impl)
        for candidate in context.candidates
        if candidate.id in available
        and (impl := model.implementation(candidate.id)) is not None
        and not candidate.facts.get("explicit_only")
    ]
    if not feasible:
        return (), None
    legal_variants = tuple(dict.fromkeys(impl.variant for _, impl in feasible))
    problem = _problem_from_cost_context(context, family, workload)
    if problem is None:
        return (), None

    # Tier 2: External FLAGMEGA_SCHEDULE_TUNING_FILE always wins across all legal variants.
    ext_rule, ext_source = lookup_schedule_rule_with_source(
        hardware, problem, allowed_variants=legal_variants, external_only=True,
    )
    if ext_rule is not None:
        pool = (
            [(cand, impl) for cand, impl in feasible if impl.variant == ext_rule.variant]
            if ext_rule.variant is not None
            else feasible
        )
        if pool:
            best_score = max(_rule_parameter_match_score(cand, ext_rule) for cand, _ in pool)
            winners = tuple(
                cand.id for cand, _ in pool if _rule_parameter_match_score(cand, ext_rule) == best_score
            )
            return winners, ext_source

    # Tier 3: Built-in [[schedule_rules]] for explicit matching variants.
    rule, source = lookup_schedule_rule_with_source(
        hardware, problem, allowed_variants=legal_variants,
    )
    if rule is not None and rule.variant is not None and rule.variant in legal_variants:
        pool = [(cand, impl) for cand, impl in feasible if impl.variant == rule.variant]
        best_score = max(_rule_parameter_match_score(cand, rule) for cand, _ in pool)
        winners = tuple(cand.id for cand, _ in pool if _rule_parameter_match_score(cand, rule) == best_score)
        return winners, source
    return (), None


def select_configured_launch(
    module,
    node,
    target,
    base_candidate,
    candidates,
    workload,
    *,
    external_only: bool = False,
) -> tuple[str | None, str | None]:
    """Select a launch geometry candidate from Tier 2 external or Tier 3 built-in rules."""
    from flagmega.ir.schemas.launch_geometry import LaunchGeometry

    hardware = getattr(target, "hardware", None)
    if hardware is None or len(candidates) <= 1:
        return None, None
    impl = getattr(target, "implementation_catalog", lambda _: None)("triton")
    if impl is None:
        from flagmega.compiler.core.codegen.triton.implementation import implementation_catalog_for

        impl = implementation_catalog_for(target)
    base_impl = impl.implementation(base_candidate.id)
    if base_impl is None:
        return None, None

    from flagmega.compiler.core.codegen.triton.families.legacy_workload import CostContext

    context = CostContext(module, target, node, (base_candidate,))
    problem = _problem_from_cost_context(context, base_impl.family, workload)
    if problem is None:
        return None, None

    rule, source = lookup_schedule_rule_with_source(
        hardware, problem, variant=base_impl.variant, external_only=external_only,
    )
    if rule is None and external_only:
        rule, source = lookup_schedule_rule_with_source(
            hardware, problem, variant=None, external_only=True,
        )
    if rule is None:
        return None, None

    c = rule.candidate
    best_id: str | None = None
    best_rank: tuple[int, int, int, int] = (0, 0, 0, 0)
    for candidate in candidates[1:]:
        geometry = LaunchGeometry.from_data(candidate.parameters["geometry"])
        if geometry.base_candidate not in (None, base_candidate.id):
            continue
        if any(
            value is not None and node.metadata.get(key, value) != value
            for key, value in (
                ("kernel_num_warps", geometry.num_warps),
                ("kernel_maxnreg", geometry.maxnreg),
                ("kernel_cluster_size", geometry.cluster_size),
            )
        ):
            continue
        if geometry.num_warps is not None and geometry.num_warps != c.num_warps:
            continue
        if geometry.maxnreg is not None and c.maxnreg is not None and geometry.maxnreg != c.maxnreg:
            continue
        if geometry.cluster_size is not None and geometry.cluster_size != c.cluster_size:
            continue
        mapping = geometry.task_mapping
        if mapping is not None and c.num_blocks is not None and mapping.get("max_ctas") != c.num_blocks:
            continue
        rank = (
            int(geometry.num_warps == c.num_warps),
            int(c.maxnreg is not None and geometry.maxnreg == c.maxnreg),
            int(c.cluster_size != 1 and geometry.cluster_size == c.cluster_size),
            int(c.num_blocks is not None and mapping is not None and mapping.get("max_ctas") == c.num_blocks),
        )
        if rank > best_rank:
            best_rank = rank
            best_id = candidate.id
    return best_id, (source if best_id is not None else None)


__all__ = [
    "apply_rule_launch_options",
    "implementation_matches_hardware",
    "is_portable_variant",
    "register_schedule_fusion_role",
    "register_schedule_op_kind",
    "register_schedule_param_aliases",
    "resolve_tile_from_ladder",
    "select_configured_candidates",
    "select_configured_launch",
    "select_scheduled_implementation",
]
