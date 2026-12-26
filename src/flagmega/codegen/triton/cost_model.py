# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Deterministic roofline estimates for applicable Triton implementations."""

from math import ceil, inf, isfinite, prod, sqrt

from flagmega.codegen.triton.families.legacy_cost_estimates import (
    _adjust_family_cycles,
    _estimate_compute_cycles,
    _estimate_memory_cycles,
)
from flagmega.codegen.triton.families.legacy_workload import CostContext as CostContext
from flagmega.codegen.triton.families.legacy_workload import Workload as Workload
from flagmega.codegen.triton.families.legacy_workload import _shape, _workload
from flagmega.codegen.triton.implementation import implementation_catalog_for
from flagmega.codegen.triton.scheduler import (
    legacy_fidelity_tier,
    legacy_launch_resources,
    score_catalog_matmul,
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
    facts = candidate.facts
    if implementation.family == "routed_bank_down" and implementation.variant.startswith("dp4a_iq4_xs"):
        facts = {**facts, "activation_requantization": "lossy_q8_1"}
    rounding = ("iq4_exact_div", "iq4_round_to_even")
    if not (implementation.family == "routed_bank_down" and implementation.variant.startswith("dp4a_q5_k")):
        rounding += ("exact_div",)
    return legacy_fidelity_tier(
        candidate.parameters, facts, tuple(other.parameters for other in candidates),
        comparable_fields=("tile_n", "dp4a_tile_n", "dp4a_warps", "compute_num_warps", "pre_load", "weight_cache"),
        rounding_fields=rounding,
    )


def _grid(context, impl, params, work, topology, geometry):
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
        if op == "nn.rms_norm_rope":
            shape = _shape(value)
            if len(shape) >= 2:
                return shape[-2]
        heads = int(attrs.get("num_value_heads", attrs.get("num_heads", 1)))
        if impl.facts.get("packed_head_projection"):
            return heads * (attrs["value_head_dim"] // params["tile_state"][1])
        return heads
    if params.get("inject_ctas"):
        return params["inject_ctas"]
    if impl.family == "greedy_sample" and params.get("single_owner"):
        return min(topology.sm_count, ceil(work.width / params["vocab_tile"]))
    if isinstance(context, CostContext):
        mesh = effective_execution_mesh(context.module, context.node)
        owners = mesh.fixed_size if mesh is not None else None
        if params.get("int8_reuse_rows") and owners in (None, 1):
            from flagmega.codegen.triton.programs.kernel_programs import int8_gemv_task_geometry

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


def _fusion_credit(context, params, work, l2_bandwidth, launch):
    if not isinstance(context, CostContext) or not params.get("hc_epilogue_fusion"):
        return 0.0
    node = context.node
    if (node.op != "math.block_scaled_matmul" or work.rows != 1
            or logical_type(node.type).dtype.value != "float32"
            or node.id in {value for fn in context.module.functions for value in fn.outputs}):
        return 0.0
    exposed = {value for function in context.module.functions for value in function.outputs}
    value = node.id
    while True:
        uses = [user for user in context.module.nodes for operand in user.inputs if operand == value]
        if value in exposed or len(uses) != 1:
            return 0.0
        user, = uses
        if user.op not in ("distributed.sharded_view", "tir.buffer_view"):
            break
        value = user.id
    iq4 = node.attrs.get("weight_encoding") == "IQ4_XS" and params.get("iq4_schedule") == "fp32_simt"
    q5 = node.attrs.get("weight_encoding") == "Q5_K" and params.get("q5_k_dp4a_v4")
    if user.op == "nn.hc_pre_down_gate" and user.inputs[0] == value and (iq4 or q5):
        return launch + 2 * work.write_bytes / l2_bandwidth
    if user.op == "nn.hc_pre_collapse" and user.inputs[1] == value and iq4 and work.reduction == 256:
        count = user.attrs["hc_count"]
        if params["dp4a_tile_n"] % count == 0:
            return launch + 2 * work.write_bytes / l2_bandwidth
    return 0.0


def _topology(target):
    machine = getattr(target, "machine", None)
    return getattr(machine, "topology", None) or getattr(machine, "roofline_topology", None)


def _analytical_fallback(context, implementation, params, geometry, work):
    """Rank concrete catalog tiles when a target only declares a HardwareModel."""
    hardware = getattr(context.target, "hardware", None)
    if hardware is None or not isinstance(context, CostContext) or context.node.op != "math.matmul":
        return inf
    lhs, rhs = (logical_type(context.module.node_map[name].type) for name in context.node.inputs)
    output = logical_type(context.node.type)
    if any(getattr(value, "dtype", None) is None for value in (lhs, rhs, output)):
        return inf
    return score_catalog_matmul(
        hardware, (work.rows, work.width, work.reduction),
        (lhs.dtype, rhs.dtype, output.dtype), params, geometry,
        matrix_instructions="mma" in implementation.variant,
    )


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
    amd = getattr(target, "codegen_platform", None) == "amd"
    hopper = getattr(capability, "compute_capability", ()) == (9, 0)
    max_ctas = 16 if amd else 32 if hopper else 24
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
    tile = params.get("dp4a_tile_n", params.get("tile_n", 1))
    floor = min(64, 24 + 4 * ceil(tile / warps) + 8 * pipelined) if dp4a else 32
    if params.get("q6_k_dp4a"):
        floor = 64 if q6_prepared and warps <= 2 else 48
    if implementation.family == "routed_bank_gate_up" and params.get("v4"):
        floor = 40
    if implementation.family == "routed_bank_down" and implementation.variant == "simt_iq4_xs_v4":
        floor = 48
    registers = ((geometry.maxnreg if geometry is not None else None)
                 or facts.get("default_maxnreg") or params.get("maxnreg")
                 or (48 if dp4a else 160 if facts.get("phased_whole_head")
                     and implementation.family == "gdn_recurrent" else 96 if facts.get("whole_head_cta") else 64))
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
    if (facts.get("phased_whole_head") and implementation.family == "gdn_recurrent"
            or implementation.family == "routed_bank_gate_up"):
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
        amd,
        capability,
        implementation,
        hopper,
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
    fusion = _fusion_credit(context, params, work, l2, topology.ordinary_launch_cycles)
    return (max(mem, compute) + 0.15 * min(mem, compute)
            + sync * topology.grid_sync_cycles + phases * 0.15 * topology.ordinary_launch_cycles - fusion)


def choose_best_implementation(model, family, available, context):
    rank = {candidate: index for index, candidate in enumerate(model.preferences.get(family, ()))}
    workload = _workload(context, family)
    scored = []
    preferences = []
    has_prepared_q6 = any(candidate.parameters.get("prequantize_q8_1") for candidate in context.candidates)
    for candidate in context.candidates:
        if candidate.id not in available:
            continue
        impl = model.implementation(candidate.id)
        if impl is None or candidate.facts.get("explicit_only"):
            continue
        cost = score_implementation(context, impl, candidate=candidate, workload=workload)
        declaration = candidate.facts.get("launch_geometry", {})
        if (candidate.parameters.get("dp4a_vector_header") or candidate.facts.get("phased_whole_head")
                or family == "routed_bank_gate_up") and isinstance(context, CostContext):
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
            if candidate.parameters.get("prequantize_q8_1") and workload.rows == 1:
                # Paired SwiGLU Q6_K (shared_gate_up, N=512) benefits from 4-row tiles
                # to eliminate 64-CTA wave tails; wider projections stay at 8 rows.
                paired = isinstance(context, CostContext) and context.node.attrs.get("paired_swiglu", False)
                want_tile = 4 if paired else 8
                if candidate.parameters.get("tile_n") == want_tile:
                    cost *= 0.92
            if family == "gdn_recurrent" and candidate.facts.get("whole_head_cta"):
                cost *= 0.9 if candidate.facts.get("phased_whole_head") else 1
            if family == "gdn_recurrent" and impl.variant.startswith("sm120_v4_split"):
                cost -= _topology(context.target).grid_sync_cycles

            scored.append((tier, round(cost, 2), rank.get(candidate.id, inf), candidate.id))
            if candidate.id in rank:
                preferences.append((tier, rank[candidate.id], candidate.id))
    if not scored:
        return None
    tier, fastest, _, _ = min(scored)
    if family in ("staged_routing", "gdn_recurrent") and preferences:
        native = [
            entry for entry in preferences
            if model.implementation(entry[-1]).variant in ("warp", "sm120_v4_split")
        ]
        if native:
            return min(native)[-1]
    if (family in ("block_fp8", "matmul_glu", "sparse_experts_gate_up", "sparse_experts_down",
                   "partitioned_sparse_experts_down")
            and preferences and isinstance(context, CostContext)
            and (family != "block_fp8" or not context.node.attrs.get("weight_encoding"))):
        return min(preferences)[-1]
    # Keep the reviewed cooperative descriptor sequence. Their transport and
    # producer/consumer overlap are already tuned for the persistent entry.
    if (family in ("dense_matmul", "dense_matmul_glu", "qkv_parallel_linear")
            and preferences and isinstance(context, CostContext)
            and (context.node.op in ("math.packed_dense_matmul", "ftt.packed_matmul",
                                     "ftt.matmul_norm_stats")
                 or any(c.parameters.get("packed_layout") for c in context.candidates))):
        return min(preferences)[-1]
    within_tie = (score for score in scored if score[0] == tier
                  and score[1] <= fastest + abs(fastest) * 0.01)
    return min(within_tie, key=lambda score: (score[2], score[3]))[-1]


def choose_best_launch_geometry(module, node, target, base_candidate, candidates):
    """Change the implementation launch only for a material modeled gain."""
    impl = implementation_catalog_for(target).implementation(base_candidate.id)
    if impl is None:
        return "default"
    context = CostContext(module, target, node, (base_candidate,))
    workload = _workload(context, impl.family)
    default = score_implementation(context, impl, workload=workload)
    alternatives = []
    for candidate in candidates[1:]:
        geometry = LaunchGeometry.from_data(candidate.parameters["geometry"])
        if (geometry.base_candidate in (None, base_candidate.id)
                and all(value is None or node.metadata.get(key, value) == value for key, value in (
                    ("kernel_num_warps", geometry.num_warps), ("kernel_maxnreg", geometry.maxnreg),
                ))):
            cost = score_implementation(context, impl, geometry=geometry, workload=workload)
            if isfinite(cost):
                if (module.metadata.get("dense_projection_encoding") == "Q6_K"
                        and base_candidate.parameters.get("prequantize_q8_1")
                        and (geometry.num_warps, geometry.maxnreg) == (4, 64)):
                    # Two-warps at 64 registers spills in the QSA call frame.
                    return candidate.id
                alternatives.append((cost, candidate.id))
    if alternatives:
        cost, winner = min(alternatives)
        if default - cost >= 0.02 * abs(default) and cost < default:
            return winner
    return "default"
