# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Structured validation."""

import re
from collections import Counter

from flagmega.abi.package.package_plan import plain_package_value
from flagmega.abi.package.provider import fixed_projection_geometry, launch_policy, phase_role
from flagmega.abi.programs.prefill_projection import (
    pooled_prefill_split_score,
    pooled_verify_rank_geometry,
    pooled_verify_rank_launches,
    prefill_slice_recipe,
)
from flagmega.abi.programs.routed_experts import (
    COMPACT_DOWN_PHASES,
    COMPACT_GATE_PHASES,
    COMPACT_GROUPED_FORK,
    COMPACT_GROUPED_PROJECTIONS,
    GROUPED_FAMILY,
    compact_down_config,
    compact_gate_config,
    compact_gather_warps,
    compact_grouped_grids,
    compact_grouped_streams,
    compact_register_limit,
)
from flagmega.errors import ArtifactError, CodegenError
from flagmega.ir import ceil_div
from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe
from flagmega.ir.schemas.shape_bucket import BINDING_KEY, SPECULATIVE_VERIFY_ROLE
from flagmega.ir.schemas.states.speculative_verify import MAX_SMALL_T
from flagmega.ir.tir.kernels.kernel_dispatch import kernel_dispatch_for_call
from flagmega.ir.types.dim_expr import is_bounded_rows
from flagmega.ir.types.distributed_inference import tensor_of


def _verify_structured_programs(codegen, module, abi, raw, requests):
    from flagmega.abi.programs.checks.projection_validation import (
        _block_unpack_geometry,
        _is_paged_flash_union,
        _is_prefill_cache_update,
        _projection_rows,
        _verify_chunked_wy,
        _verify_hc8_m8,
        _verify_hc8_pre_mix,
        _verify_paged_flash_union,
        _verify_phased_projection,
        _verify_prefill_cache_update,
        _wy_parameters,
    )
    from flagmega.abi.programs.validation import (
        _expected_dynamic,
        _invocation_key,
        _selected_parameters,
        _verify_bounded_pdl,
        _verify_shared_expert_launches,
        _verify_structured_launch,
        verify_structured_schedule,
    )

    message = "Structured invocations or physical bindings differ from the typed TIR plan."
    verify_structured_schedule(module, codegen.get("program_execution"), raw, message=message)
    _verify_shared_expert_launches(module, raw, codegen["runtime_binding"])
    pdl_entries = _verify_bounded_pdl(module, abi, raw, codegen["runtime_binding"])
    by_calls = {(request["function"], tuple(request["calls"])): request for request in requests}
    selected = _selected_parameters(module)
    call_phases = Counter(
        (call, tuple(spec["call_path"]))
        for spec in raw if spec.get("invocation_kind") == "program"
        for call in spec.get("calls", ())
    )
    result = []
    wy_verified_end = 0
    for index, spec in enumerate(raw):
        grid = spec["grid"]
        if (not isinstance(grid, (list, tuple)) or len(grid) != 3
                or any(type(axis) is not int or axis <= 0 for axis in grid)
                or type(spec["num_warps"]) is not int or spec["num_warps"] not in {1, 2, 4, 8, 16, 32}
                or tuple(spec["dynamic_argument_indices"]) != _expected_dynamic(spec, codegen)):
            raise ArtifactError(message)
        calls, path = _invocation_key(spec)
        # Program IDs can recur in different host call scopes. The source
        # projection may also combine adjacent typed program steps.
        matches = [request for (_, owned), request in by_calls.items() if calls == owned]
        if len(matches) == 1:
            request = matches[0]
            request = {**request, "launch_pdl": True} if spec["entry_symbol"] in pdl_entries else request
            phase_count = max((call_phases[call, path] for call in calls), default=1)
            params = selected.get(calls[0], {})
            hc8_m8 = params.get("hc8_verify_m8")
            if phase_count == 1:
                if hc8_m8 or (params.get("verify_query_rows") and phase_role(params) == "paged_flash"):
                    request = {**request, "num_warps": 8}
                elif params.get("verify_q8_input_k"):
                    request = {**request, "num_warps": 8 if params.get("verify_q8_output") is not None else 4}
            _verify_structured_launch(spec, request, abi, selected, phase_count, message)
            if _is_prefill_cache_update(matches[0], selected, abi.target_platform):
                _verify_prefill_cache_update(raw, index, matches[0], phase_count, module)
            elif _is_paged_flash_union(matches[0], selected, abi.target_platform, module):
                _verify_paged_flash_union(raw, index, matches[0], phase_count, module, params)
            elif _is_pooled_qsa_indexer(matches[0], selected, abi.target_platform, module):
                _verify_pooled_qsa_indexer(raw, index, matches[0], phase_count, module, selected)
            elif unpack := _block_unpack_geometry(matches[0], selected, abi.target_platform):
                _verify_phased_projection(raw, index, matches[0], phase_count, module, *unpack)
            elif mix_rows := selected.get(calls[0], {}).get("hc8_pre_mix_rows"):
                _verify_hc8_pre_mix(raw, index, request, phase_count, mix_rows, params.get("verify_hc8_tile_n", 32),
                                    params.get("verify_hc8_token_tile", 8),
                                    packed_schedule=params.get("verify_hc8_packed_schedule", False),
                                    token_rows=_projection_rows(module, calls[0]))
            elif hc8_m8:
                _verify_hc8_m8(raw, index, request, phase_count, params.get("verify_hc8_tile_n", 32),
                                     params.get("verify_hc8_token_tile", 8), _projection_rows(module, calls[0]))
            elif wy := _wy_parameters(matches[0], selected, abi.target_platform):
                wy_verified_end = _verify_chunked_wy(raw, index, matches[0], phase_count, wy, wy_verified_end)
            elif _is_compact_grouped(matches[0], selected, module):
                _verify_compact_grouped(
                    raw, index, matches[0], phase_count, selected[calls[0]],
                    return_parts=kernel_dispatch_for_call(module, module.node_map[calls[0]]).semantic_attrs.get(
                        "preweighted_parts", False),
                )
            else:
                _verify_dynamic_phase_geometry(
                    raw, index, matches[0], phase_count, params, codegen.get("target_architecture"),
                )
        elif "dynamic_grid_expressions" in spec:
            raise ArtifactError("Dynamic launch has no unique typed program.")
        result.append({**spec, "grid": tuple(grid),
                       "dynamic_argument_indices": tuple(spec["dynamic_argument_indices"])})
    return tuple(result)


def _verify_dynamic_phase_geometry(raw, index, request, phase_count, parameters, architecture):
    from flagmega.abi.programs.validation import _verify_dynamic_grid

    if recipes := parameters.get("native_phase_launch_recipes"):
        _verify_native_phase_recipes(raw, index, request, phase_count, recipes)
        return
    spec = raw[index]
    if (fixed_projection_geometry(architecture) and len(request["calls"]) == 1
            and parameters.get("family") == "slice" and phase_count == 1):
        tuned = prefill_slice_recipe(request.get("launch_recipe"))
        if tuned and plain_package_value(spec.get("launch_recipe")) == tuned.to_data():
            request = {**request, "launch_recipe": tuned.to_data()}
    _verify_dynamic_grid(spec, request)


def _verify_native_phase_recipes(raw, index, request, phase_count, recipes):
    from flagmega.abi.programs.validation import _invocation_key, _verify_dynamic_grid

    message = "Native phase launches differ from their ordered typed task recipes."
    if phase_count != len(recipes):
        raise ArtifactError(message)

    def matches(spec, phase):
        symbol = re.escape(f"{request['symbol']}_{phase}")
        return re.fullmatch(symbol + r"(?:_abi[0-9_]*)?", spec["entry_symbol"])

    spec = raw[index]
    offset = next((i for i, (name, _, _) in enumerate(recipes) if matches(spec, name)), None)
    if offset is None or index < offset:
        raise ArtifactError(message)
    first = index - offset
    phases = raw[first:first + phase_count]
    if len(phases) != phase_count:
        raise ArtifactError(message)
    for launch, (name, raw_recipe, warps) in zip(phases, recipes, strict=True):
        recipe = TaskLaunchRecipe.from_data(raw_recipe)
        if (_invocation_key(launch) != _invocation_key(spec) or not matches(launch, name)
                or tuple(launch["grid"]) != recipe.grid_upper_bound or launch["num_warps"] != warps
                or launch["requires_grid_wide_sync"]
                or plain_package_value(launch.get("launch_recipe")) != recipe.to_data()):
            raise ArtifactError(message)
        _verify_dynamic_grid(launch, {"launch_recipe": raw_recipe})


def _is_compact_grouped(request, selected, module):
    calls = request["calls"]
    if (len(calls) != 1 or selected.get(calls[0], {}).get("family") != GROUPED_FAMILY
            or module.metadata.get(BINDING_KEY, {}).get("role") != SPECULATIVE_VERIFY_ROLE):
        return False
    node = module.node_map[calls[0]]
    operands = tuple(tensor_of(module.node_map[value].type) for value in node.inputs)
    offsets, ids, hidden = operands[3], operands[4], operands[6]
    dispatch = kernel_dispatch_for_call(module, node)
    tokens = ids.shape[0]
    params = selected[calls[0]]
    return (is_bounded_rows(tokens, max_rows=MAX_SMALL_T)
            and params.get("compact_tokens", 8) == tokens.maximum
            and (ids.shape[1].value, offsets.shape[1].value, hidden.shape[1].value,
                 dispatch.semantic_attrs["intermediate_dim"]) == (8, 256, 2048, 512))


def _verify_compact_grouped(raw, index, request, phase_count, parameters, *, return_parts):
    from flagmega.abi.programs.validation import _invocation_key

    try:
        grids = compact_grouped_grids(parameters)
        if return_parts:
            grids = grids[:-1]
        projection_configs = {}
        for cold in (False, True):
            projection_configs[COMPACT_GATE_PHASES[cold]] = compact_gate_config(parameters, cold=cold)[-2:]
            projection_configs[COMPACT_DOWN_PHASES[cold]] = compact_down_config(parameters, cold=cold)[-2:]
        gather_warps = compact_gather_warps(parameters)
    except CodegenError as error:
        raise ArtifactError(str(error)) from error
    parent = request["symbol"]
    symbols = (parent, *(f"{parent}_grouped_{i}" for i in range(1, len(grids))))
    entry = raw[index].get("entry_symbol")
    first = index - symbols.index(entry) if entry in symbols else -1
    phases = raw[first:first + len(symbols)] if first >= 0 else ()
    if (phase_count != len(symbols) or tuple(phase.get("entry_symbol") for phase in phases) != symbols
            or any(_invocation_key(phase) != _invocation_key(raw[index]) for phase in phases)):
        raise ArtifactError(f"Compact NVFP4 verification requires {len(symbols)} ordered launches.")
    for i, (phase, grid) in enumerate(zip(phases, grids, strict=True)):
        fork = i == COMPACT_GROUPED_FORK
        streams = compact_grouped_streams(parameters, i)
        warps, stages = projection_configs.get(i, (4, 1))
        compile_options = {"num_stages": stages} if i in COMPACT_GROUPED_PROJECTIONS else None
        maxnreg = compact_register_limit(parameters, i)
        if (tuple(phase["grid"]) != (grid, 1, 1) or phase["num_warps"] != (gather_warps if fork else warps)
                or phase.get("compile_options") != compile_options or phase.get("maxnreg") != maxnreg
                or phase["requires_grid_wide_sync"]
                or phase.get("stream_index", 0) != streams.get("stream_index", 0)
                or any(phase.get(key, False) is not streams.get(key, False)
                       for key in ("fork_gather", "join_gather", "publish_gather_inputs"))):
            raise ArtifactError("Compact NVFP4 verification differs from its typed gather and projection schedule.")


def _is_pooled_qsa_indexer(request, selected, platform, module):
    if not launch_policy(platform).projected_phases or len(request["calls"]) != 1:
        return False
    params = selected.get(request["calls"][0], {})
    if params.get("family") != "qsa_indexer":
        return False
    from flagmega.ir.schemas.states.paged_attention import paged_attention_state_config_from_type

    node = module.node_map[request["calls"][0]]
    return paged_attention_state_config_from_type(module.node_map[node.inputs[1]].type).pooled_ratio is not None


def _pooled_qsa_score_schedules(params, max_tokens, strip, pages):
    score_grids = (
        (((strip + 31) // 32) * ((pages + 15) // 16), 1, 1),
        (((strip + 31) // 32) * ((pages + 7) // 8), 1, 1),
        (((strip + 63) // 64) * ((pages + 7) // 8), 1, 1),
        (((strip + 63) // 64) * ((pages + 3) // 4), 1, 1),
    )
    if params.get("verify_parallel_rows"):
        score_grids = (((strip + 3) // 4 * ((pages + 3) // 4), 1, 1),)
    score_schedules = {(grid, 4) for grid in score_grids}
    if not params.get("transactional_verify") and not params.get("verify_parallel_rows"):
        split_grid = pooled_prefill_split_score(max_tokens, strip, pages)
        if split_grid is not None:
            score_schedules.add((split_grid, 8))
    return score_schedules


def _verify_pooled_qsa_indexer(raw, index, request, phase_count, module, selected):
    from flagmega.abi.programs.validation import _invocation_key, _verify_dynamic_grid
    from flagmega.ir.schemas.states.paged_attention import paged_attention_state_config_from_type

    call = request["calls"][0]
    params = selected[call]
    node = module.node_map[call]
    config = paged_attention_state_config_from_type(module.node_map[node.inputs[1]].type)
    parent = request["symbol"]
    if phase_role(params) == "prepared_prefill":
        tokens = tensor_of(module.node_map[node.inputs[0]].type).shape[0]
        max_tokens = tokens.maximum
        strip = min(max_tokens, 512)
        strips = (max_tokens + strip - 1) // strip
        # Old executable packages retain the serial radix schedule.
        rank_launches = ()
        if params.get("verify_parallel_rows") and strips == 1 and phase_count != 3:
            ratio = config.pooled_ratio
            attrs = kernel_dispatch_for_call(module, node).semantic_attrs
            rank = pooled_verify_rank_geometry(config.max_sequence_length // ratio, ratio,
                                               int(attrs["token_budget"]), strip)
            rank_launches = pooled_verify_rank_launches(strip, rank)
        symbols = [f"{parent}_commit"]
        for s in range(strips):
            symbols.append(f"{parent}_score_{s}")
            symbols.extend(f"{parent}_{phase}" for phase, _ in rank_launches)
            symbols.append(parent if s == strips - 1 else f"{parent}_radix_{s}")
        entry = raw[index].get("entry_symbol")
        first = index - symbols.index(entry) if entry in symbols else -1
        phases = raw[first:first + len(symbols)] if first >= 0 else ()
        if (phase_count != len(symbols) or len(phases) != len(symbols)
                or [p.get("entry_symbol") for p in phases] != symbols):
            raise ArtifactError("Pooled prefill QSA requires ordered commit/score/radix launches.")
        for phase in phases:
            if _invocation_key(phase) != _invocation_key(raw[index]) or phase["requires_grid_wide_sync"]:
                raise ArtifactError("Pooled prefill QSA launch differs from its typed schedule.")
        pool = request
        if params.get("verify_parallel_rows"):
            recipe = TaskLaunchRecipe(ceil_div(tokens, config.pooled_ratio), 1, "ordinary")
            pool = {**request, "launch_recipe": recipe.to_data()}
        _verify_dynamic_grid(phases[0], pool)
        score_schedules = _pooled_qsa_score_schedules(params, max_tokens, strip, config.num_blocks)
        for s in range(strips):
            begin = 1 + (2 + len(rank_launches)) * s
            score = phases[begin]
            if (tuple(score["grid"]), score["num_warps"]) not in score_schedules:
                raise ArtifactError("Pooled prefill QSA score grid differs from its verified schedule.")
            _verify_dynamic_grid(score, {})
            for offset, (_, grid) in enumerate(rank_launches, start=1):
                rank_phase = phases[begin + offset]
                if tuple(rank_phase["grid"]) != grid or rank_phase["num_warps"] != 4:
                    raise ArtifactError("Pooled verify ranking launch differs from its verified schedule.")
                _verify_dynamic_grid(rank_phase, {})
            radix_p = phases[begin + 1 + len(rank_launches)]
            if tuple(radix_p["grid"]) != (strip, 1, 1):
                raise ArtifactError("Pooled prefill QSA radix grid differs from its verified schedule.")
            _verify_dynamic_grid(radix_p, {})
        return
    # Decode pooled QSA: commit -> (optional score) -> radix
    can_rank = config.max_sequence_length > int(node.attrs["token_budget"])
    symbols = [f"{parent}_commit"] + ([f"{parent}_score"] if can_rank else []) + [parent]
    entry = raw[index].get("entry_symbol")
    first = index - symbols.index(entry) if entry in symbols else -1
    phases = raw[first:first + len(symbols)] if first >= 0 else ()
    if phase_count != len(symbols) or len(phases) != len(symbols) or [p.get("entry_symbol") for p in phases] != symbols:
        raise ArtifactError("Pooled decode QSA requires ordered commit/score/radix launches.")
    for phase in phases:
        if _invocation_key(phase) != _invocation_key(raw[index]) or phase["requires_grid_wide_sync"]:
            raise ArtifactError("Pooled decode QSA launch differs from its typed schedule.")
        _verify_dynamic_grid(phase, {})


def _verify_ordered_prefill_phase(raw, index, request, phase_count, suffix, tasks, warps, *, prepare_recipe=None):
    from flagmega.abi.programs.validation import _invocation_key, _verify_dynamic_grid

    spec = raw[index]
    prepare_symbol = f'{request["symbol"]}_{suffix}'
    first = index if spec.get("entry_symbol") == prepare_symbol else max(0, index - 1)
    phases = raw[first:first + 2]
    if phase_count != 2 or len(phases) != 2:
        raise ArtifactError(f"Prefill {suffix} requires two ordered launches.")
    prepare, compute = phases
    grid = (tasks, 1, 1) if isinstance(tasks, int) else tasks
    if prepare_recipe:
        grid = prepare_recipe.grid_upper_bound
        if plain_package_value(prepare.get("launch_recipe")) != prepare_recipe.to_data():
            raise ArtifactError(f"Prefill {suffix} differs from the typed preparation recipe.")
        _verify_dynamic_grid(prepare, {"launch_recipe": prepare_recipe.to_data()})
    elif "launch_recipe" in prepare or "dynamic_grid_expressions" in prepare:
        raise ArtifactError(f"Prefill {suffix} requires a static preparation launch.")
    if (_invocation_key(prepare) != _invocation_key(compute)
            or prepare.get("entry_symbol") != prepare_symbol
            or compute.get("entry_symbol") != request["symbol"]
            or tuple(prepare["grid"]) != grid or prepare["num_warps"] != warps
            or prepare["requires_grid_wide_sync"] or compute["num_warps"] != request["num_warps"]):
        raise ArtifactError(f"Prefill {suffix} launch differs from the typed compute schedule.")
    _verify_dynamic_grid(compute, request)
    return prepare, compute
