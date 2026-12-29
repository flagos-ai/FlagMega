# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Deterministic roofline estimates for applicable Triton implementations."""

from math import ceil, inf, isfinite, prod, sqrt

from flagmega.compiler.core.codegen.triton.cost_hooks import family_cost_hooks, op_grid_hook
from flagmega.compiler.core.codegen.triton.families.legacy_cost_estimates import (
    _adjust_family_cycles,
    _estimate_compute_cycles,
    _estimate_memory_cycles,
)
from flagmega.compiler.core.codegen.triton.families.legacy_workload import CostContext as CostContext
from flagmega.compiler.core.codegen.triton.families.legacy_workload import Workload as Workload
from flagmega.compiler.core.codegen.triton.families.legacy_workload import _workload
from flagmega.compiler.core.codegen.triton.families.selection.dispatch import (
    select_configured_candidates,
    select_configured_launch,
)
from flagmega.compiler.core.codegen.triton.implementation import implementation_catalog_for
from flagmega.compiler.core.codegen.triton.scheduler import (
    legacy_fidelity_tier,
    legacy_launch_resources,
    score_catalog_op,
)
from flagmega.contracts.requirements import candidate_requirements
from flagmega.ir import (
    LaunchGeometry,
    logical_type,
)
from flagmega.ir.schemas.execution_mesh import effective_execution_mesh
from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe
from flagmega.ir.tir.kernels.kernel_dispatch import kernel_dispatch_of


def static_shared_memory_bytes(implementation):
    return sum(workspace.maximum_nbytes for workspace in implementation.shared_workspaces)


def shared_memory_legal_candidates(target, candidates):
    """Keep oversize choices only when needed for the existing diagnostics."""
    model = implementation_catalog_for(target)
    limit = getattr(target.capability, "max_shared_memory_bytes", inf)
    legal = tuple(candidate for candidate in candidates
                  if (impl := model.implementation(candidate.id)) is None
                  or static_shared_memory_bytes(impl) <= limit)
    return legal or tuple(candidates)


def _fidelity_tier(implementation, candidate, candidates):
    hooks = family_cost_hooks(implementation.family)
    facts = (
        hooks.fidelity_facts(implementation=implementation, facts=candidate.facts)
        if hooks is not None and hooks.fidelity_facts is not None
        else candidate.facts
    )
    rounding = (
        hooks.fidelity_rounding(implementation=implementation)
        if hooks is not None and hooks.fidelity_rounding is not None
        else ("iq4_exact_div", "iq4_round_to_even", "exact_div")
    )
    return legacy_fidelity_tier(
        candidate.parameters, facts, tuple(other.parameters for other in candidates),
        comparable_fields=("tile_n", "dp4a_tile_n", "dp4a_warps", "compute_num_warps", "pre_load", "weight_cache"),
        rounding_fields=rounding,
    )


def _grid(context, impl, params, work, topology, geometry):
    hooks = family_cost_hooks(impl.family)
    mapping = geometry.task_mapping if geometry and geometry.task_mapping else params.get("task_mapping")
    if mapping and "work_size" in mapping:
        recipe = TaskLaunchRecipe.from_data(mapping)
        if isinstance(recipe.task_count, int) or recipe.task_count.is_fixed:
            return prod(recipe.resolve(sm_count=topology.sm_count))
        upper = recipe.grid_upper_bound[0]
        return min(upper, topology.sm_count * recipe.ctas_per_sm) if recipe.program_kind == "persistent" else upper
    if impl.facts.get("whole_head_cta"):
        tasks = impl.facts.get("tasks_per_owner")
        if tasks is not None:
            return int(tasks)
        node = getattr(context, "node", None)
        if node is not None:
            op, attrs = node.op, node.attrs
            value = context.module.node_map[node.inputs[0]].type
        else:
            function = getattr(context, "function", None)
            dispatch = kernel_dispatch_of(function) if function is not None else None
            if dispatch is None:
                return 1
            op, attrs = dispatch.semantic_op, dispatch.semantic_attrs
            value = function.parameter_map[dispatch.arguments[0]].type
        grid_override = op_grid_hook(op)
        if grid_override is not None and (custom := grid_override(value=value, attrs=attrs, params=params)) is not None:
            return custom
        heads = int(attrs.get("num_value_heads", attrs.get("num_heads", 1)))
        if impl.facts.get("packed_head_projection"):
            return heads * (attrs["value_head_dim"] // params["tile_state"][1])
        return heads
    if params.get("inject_ctas"):
        return params["inject_ctas"]
    if hooks is not None and hooks.grid is not None:
        custom_grid = hooks.grid(params=params, work=work, topology=topology)
        if custom_grid is not None:
            return custom_grid
    if isinstance(context, CostContext):
        mesh = effective_execution_mesh(context.module, context.node)
        owners = mesh.fixed_size if mesh is not None else None
        if params.get("int8_reuse_rows") and owners in (None, 1):
            from flagmega.compiler.core.codegen.triton.programs.kernel_programs import int8_gemv_task_geometry

            tasks = int8_gemv_task_geometry(work.rows, work.width, work.reduction,
                                           reuse_rows=True, shape_tuning=params.get("int8_shape_tuning", False),
                                           block_k=context.node.attrs.get("weight_block_k", 128))
            if tasks is not None:
                return tasks[0]
        tile = params.get("dp4a_tile_n") or (params["tile_n"] if params.get("q6_k_dp4a") else None)
        if tile and owners in (None, 1):
            return ceil(work.width / tile) * work.routes
        elements = params.get("elements_per_program")
        if elements and owners in (None, 1):
            return max(1, ceil(work.width / elements))
        if owners:
            return owners
    placements = context.target.options.placements
    return max(prod(placement.hierarchy) for placement in placements)


def _topology(target):
    machine = getattr(target, "machine", None)
    return getattr(machine, "topology", None) or getattr(machine, "roofline_topology", None)


def _analytical_fallback(context, implementation, params, geometry, work):
    """Rank concrete catalog tiles when a target only declares a HardwareModel."""
    hardware = getattr(context.target, "hardware", None)
    if hardware is None or not isinstance(context, CostContext):
        return inf
    inputs = [logical_type(context.module.node_map[name].type) for name in context.node.inputs]
    output = logical_type(context.node.type)
    if not inputs or getattr(output, "dtype", None) is None:
        return inf
    lhs_dtype = getattr(inputs[0], "dtype", None)
    rhs_dtype = getattr(inputs[1], "dtype", lhs_dtype) if len(inputs) > 1 else lhs_dtype
    if lhs_dtype is None or rhs_dtype is None:
        return inf
    return score_catalog_op(
        hardware, context.node.op, (work.rows, work.width, work.reduction),
        (lhs_dtype, rhs_dtype, output.dtype), params, geometry,
        matrix_instructions="mma" in implementation.variant,
    )


def _max_blocks_per_unit(target) -> int:
    hardware = getattr(target, "hardware", None)
    compute = getattr(hardware, "compute", None)
    limit = getattr(compute, "max_blocks_per_unit", None)
    return limit if isinstance(limit, int) and limit > 0 else 24


def score_implementation(context, implementation, *, candidate=None, geometry=None, workload=None):
    """Estimate cycles for legacy targets or microseconds for analytical profiles."""
    target = context.target
    capability = target.capability
    topology = _topology(target)
    if candidate is None:
        candidate = next((value for value in context.candidates if value.id == implementation.id), None)
    requires = tuple(dict.fromkeys((*implementation.requires,
                                   *(candidate_requirements(candidate) if candidate is not None else ()))))
    shared = static_shared_memory_bytes(implementation)
    if not capability.supports(requires) or shared > capability.max_shared_memory_bytes:
        return inf
    params = implementation.parameters if candidate is None else {**implementation.parameters, **candidate.parameters}
    facts = implementation.facts
    work = workload or _workload(context, implementation.family)
    if topology is None:
        return _analytical_fallback(context, implementation, params, geometry, work)
    sm_count = topology.sm_count
    max_ctas = _max_blocks_per_unit(target)
    dp4a = (any("dp4a" in key and key not in ("dp4a_tile_n", "dp4a_warps")
                and value is True for key, value in params.items())
            or "dp4a" in implementation.variant)
    dp4a = dp4a and not (params.get("fp32_simt") or params.get("iq4_schedule") == "fp32_simt")
    tc = "mma" in implementation.variant or "mma" in implementation.id or "wmma" in requires
    pipelined = (any(params.get(key) for key in ("pre_load", "pipeline", "dp4a_pipeline"))
                 or str(params.get("iq4_schedule")).startswith("pipelined_"))
    q6_prepared = params.get("prequantize_q8_1")
    warps = (geometry.num_warps if geometry is not None else None) or (
        params.get("consumer_warps", 0) + params.get("producer_warps", 0)
        or (4 if q6_prepared else params.get("compute_num_warps"))
        or params.get("num_warps")
        or params.get("dp4a_warps")
        or 4
    )
    threads = warps * capability.warp_size
    if threads > capability.max_threads_per_block:
        return inf
    hooks = family_cost_hooks(implementation.family)
    tile = params.get("dp4a_tile_n", params.get("tile_n", 1))
    floor = min(64, 24 + 4 * ceil(tile / warps) + 8 * pipelined) if dp4a else 32
    if params.get("q6_k_dp4a"):
        floor = 64 if q6_prepared and warps <= 2 else 48
    if hooks is not None and hooks.register_floor is not None:
        custom_floor = hooks.register_floor(implementation=implementation, params=params)
        if custom_floor is not None:
            floor = custom_floor
    custom_regs = (
        hooks.default_registers(facts=facts, implementation=implementation)
        if hooks is not None and hooks.default_registers is not None
        else None
    )
    registers = ((geometry.maxnreg if geometry is not None else None)
                 or facts.get("default_maxnreg") or params.get("maxnreg")
                 or (48 if dp4a else custom_regs if custom_regs is not None
                     else 96 if facts.get("whole_head_cta") else 64))
    spill = 1 + 0.35 * max(0, floor - registers) / 8
    if params.get("pre_load") and dp4a:
        shared += ceil(work.reduction / 32) * 36
    resident = legacy_launch_resources(capability, warps=warps, registers=registers, shared=shared, max_ctas=max_ctas)
    if not resident:
        return inf
    grid = _grid(context, implementation, params, work, topology, geometry)
    capacity = sm_count * resident
    waves = ceil(grid / capacity)
    wave_efficiency = grid / (waves * capacity)
    coverage = min(1, grid * min(warps, 8) / (sm_count * 4))
    occupancy = min(1, sqrt(min(resident * warps, grid * warps / sm_count) / 12))
    active = min(grid, sm_count)
    if hooks is not None and hooks.wave_efficiency_boost is not None and hooks.wave_efficiency_boost(facts=facts):
        # These grids are sized near one wave. Credit the additional
        # occupancy headroom without counting unscheduled CTA slots as read
        # or compute work for the first wave.
        wave_efficiency *= resident / min(resident, ceil(grid / sm_count))

    mem, l2, streaming = _estimate_memory_cycles(
        topology,
        work,
        tc,
        grid,
        params,
        implementation,
        requires,
        pipelined,
        q6_prepared,
        coverage,
        occupancy,
        wave_efficiency,
        spill,
        sm_count,
        warps,
        waves,
        context,
    )

    compute = _estimate_compute_cycles(
        topology,
        tc,
        max_ctas,
        capability,
        implementation,
        work,
        dp4a,
        params,
        grid,
        sm_count,
        context,
        active,
        wave_efficiency,
        spill,
    )
    mem, compute = _adjust_family_cycles(
        params, mem, warps, compute, implementation, facts, topology, dp4a, tile, streaming, registers, floor, work
    )
    sync = facts.get("internal_grid_barriers", 0) + ("grid_sync" in requires) + bool(params.get("split_k"))
    phases = (
        2
        if facts.get("phased_whole_head")
        else 1
        if q6_prepared or params.get("single_owner") or implementation.variant in ("gqa_split_kv", "ordinary_split_kv")
        else 0
    )
    return (max(mem, compute) + 0.15 * min(mem, compute)
            + sync * topology.grid_sync_cycles + phases * 0.15 * topology.ordinary_launch_cycles)


def choose_best_implementation(model, family, available, context):
    rank = {
        impl.id: -impl.priority
        for impl in model.implementations
        if impl.family == family and impl.priority > 0
    }
    workload = _workload(context, family)
    hooks = family_cost_hooks(family)
    configured, config_source = select_configured_candidates(model, family, available, context, workload)
    active_available = configured if configured else available
    if len(configured) == 1:
        only_id = configured[0]
        only_cand = next((c for c in context.candidates if c.id == only_id), None)
        only_impl = model.implementation(only_id)
        if only_cand is not None and only_impl is not None and isfinite(
            score_implementation(context, only_impl, candidate=only_cand, workload=workload)
        ):
            return only_id
    scored = []
    preferences = []
    has_prepared_q6 = any(candidate.parameters.get("prequantize_q8_1") for candidate in context.candidates)
    for candidate in context.candidates:
        if candidate.id not in active_available:
            continue
        impl = model.implementation(candidate.id)
        if impl is None or candidate.facts.get("explicit_only"):
            continue
        cost = score_implementation(context, impl, candidate=candidate, workload=workload)
        declaration = candidate.facts.get("launch_geometry", {})
        if (candidate.parameters.get("dp4a_vector_header") or candidate.facts.get("phased_whole_head")
                or (hooks is not None and hooks.search_maxnreg)) and isinstance(context, CostContext):
            options = tuple(
                score_implementation(context, impl, candidate=candidate, workload=workload,
                                     geometry=LaunchGeometry(maxnreg=cap))
                for cap in declaration.get("maxnreg", ())
            )
            cost = min((cost, *options))
        if isfinite(cost):
            tier = _fidelity_tier(impl, candidate, context.candidates)
            # Hoisting the Q6 activation is the reviewed schedule for
            # encodings that provide it. Preserve the inline explicit path.
            if has_prepared_q6 and not candidate.parameters.get("prequantize_q8_1"):
                cost += 2 * _topology(context.target).ordinary_launch_cycles
            if hooks is not None and hooks.score_adjust is not None:
                cost = hooks.score_adjust(
                    cost=cost,
                    implementation=impl,
                    candidate=candidate,
                    topology=_topology(context.target),
                )

            scored.append((tier, round(cost, 2), rank.get(candidate.id, inf), candidate.id))
            if candidate.id in rank:
                preferences.append((tier, rank[candidate.id], candidate.id))
    if not scored:
        return None
    tier, fastest, _, _ = min(scored)
    # Tier 2/3 declarative config wins before target priority hooks and roofline.
    if config_source is None and hooks is not None and hooks.prefer_priority_candidate is not None and preferences:
        preferred = hooks.prefer_priority_candidate(
            model=model,
            preferences=preferences,
            context=context,
        )
        if preferred is not None:
            return preferred
    within_tie = (score for score in scored if score[0] == tier
                  and score[1] <= fastest + abs(fastest) * 0.01)
    return min(within_tie, key=lambda score: (score[2], score[3]))[-1]


def choose_best_launch_geometry(module, node, target, base_candidate, candidates):
    """Apply Tier 2/3 config-first launch choice; fall back to roofline only when unconfigured."""
    model = implementation_catalog_for(target)
    impl = model.implementation(base_candidate.id)
    if impl is None:
        return "default"
    context = CostContext(module, target, node, (base_candidate,))
    workload = _workload(context, impl.family)

    # Tier 2: External FLAGMEGA_SCHEDULE_TUNING_FILE always takes precedence.
    ext_launch, _ = select_configured_launch(
        module, node, target, base_candidate, candidates, workload, external_only=True,
    )
    if ext_launch is not None:
        return ext_launch

    # A candidate already configured by a declarative [[schedule_rules]] entry keeps its
    # configured num_warps/maxnreg/cluster_size/num_blocks unless overridden externally.
    if base_candidate.facts.get("schedule_configured"):
        return "default"

    # Tier 3: Built-in [[schedule_rules]] override roofline when matched.
    builtin_launch, _ = select_configured_launch(
        module, node, target, base_candidate, candidates, workload, external_only=False,
    )
    if builtin_launch is not None:
        return builtin_launch

    # Tier 4: Roofline launch geometry search (only when target enables cost model).
    if not getattr(model, "use_cost_model", False) or not base_candidate.facts.get("launch_geometry"):
        return "default"
    default = score_implementation(context, impl, workload=workload)
    alternatives = []
    for candidate in candidates[1:]:
        geometry = LaunchGeometry.from_data(candidate.parameters["geometry"])
        if (geometry.base_candidate in (None, base_candidate.id)
                and all(value is None or node.metadata.get(key, value) == value for key, value in (
                    ("kernel_num_warps", geometry.num_warps),
                    ("kernel_maxnreg", geometry.maxnreg),
                    ("kernel_cluster_size", geometry.cluster_size),
                ))):
            cost = score_implementation(context, impl, geometry=geometry, workload=workload)
            if isfinite(cost):
                alternatives.append((cost, candidate.id))
    if alternatives:
        cost, winner = min(alternatives)
        if default - cost >= 0.02 * abs(default) and cost < default:
            return winner
    return "default"
