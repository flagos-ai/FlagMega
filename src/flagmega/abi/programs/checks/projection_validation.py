# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Projection validation."""

from math import prod

from flagmega.abi.package.package_plan import plain_package_value
from flagmega.abi.programs.prefill_projection import (
    HC8_TILE,
    HC8_VERIFY_SPLITS,
    HC8_VERIFY_TILE,
    Q6_K_TILE,
    hc8_affine_projection,
    hc8_pre_mix_phases,
    hc8_pre_mix_recipes,
    hc8_prefill_tile,
    hc8_unpack_tasks,
    hc8_verify_split_k,
    prefill_projection_recipe,
    q6_k_affine_row_bytes,
    q6_k_direct_unpack_recipe,
    q6_k_m8_tuning,
    q6_k_prefill_tile,
    q6_k_unpack_tasks,
)
from flagmega.abi.programs.validation import (
    _STRUCTURED_GPU_PLATFORM,
    CHUNKED_WY,
    PAGED_FLASH,
    PHASED_MMA,
    PREPARED_PREFILL,
)
from flagmega.errors import ArtifactError
from flagmega.ir import ceil_div
from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe
from flagmega.ir.schemas.states.speculative_verify import MAX_SMALL_T
from flagmega.ir.tir.kernels.kernel_dispatch import kernel_dispatch_for_call
from flagmega.ir.types.dim_expr import is_bounded_rows
from flagmega.ir.types.distributed_inference import tensor_of


def _is_prefill_cache_update(request, selected, platform):
    if platform != _STRUCTURED_GPU_PLATFORM or len(request["calls"]) != 1:
        return False
    params = selected.get(request["calls"][0], {})
    return (
        params.get("variant") == PREPARED_PREFILL
        and params.get("family") in ("update_paged_attention_kv_cache", "update_paged_attention_kv_cache_pair")
    )


def _block_unpack_geometry(request, selected, platform):
    if platform != _STRUCTURED_GPU_PLATFORM or len(request["calls"]) != 1:
        return None
    params = selected.get(request["calls"][0], {})
    warps = {"prefill_mma": 8, PHASED_MMA: 8, "hc8_mma": 4}.get(params.get("variant"))
    if params.get("family") == "block_fp8" and warps is not None and params.get("unpack_tasks"):
        return params, warps
    return None


def _hc8_projection_width(k, packed_k):
    if not packed_k:
        return k
    if k.fixed_value != packed_k + 16:
        raise ArtifactError("Invalid packed HC8 activation row size.")
    from flagmega.ir.types.dim_expr import DimConst

    return DimConst(packed_k)


def _verify_phased_projection(raw, index, request, phase_count, module, params, warps):
    from flagmega.abi.programs.checks.structured_validation import _verify_ordered_prefill_phase
    from flagmega.abi.programs.validation import _verify_dynamic_grid

    call, = request["calls"]
    node = module.node_map[call]
    q6 = params["variant"] in ("prefill_mma", PHASED_MMA)
    legacy_tasks = params["unpack_tasks"]
    dispatch = kernel_dispatch_for_call(module, node)
    value = tensor_of(module.node_map[node.inputs[0]].type)
    rows, k = value.shape
    packed_hc8_k = params.get("hc8_packed_value_k") if not q6 else None
    k = _hc8_projection_width(k, packed_hc8_k)
    width = params.get("verify_output_width")
    if width is None:
        output = node.type.fields[0] if params.get("verify_q8_output") is not None else node.type
        width = tensor_of(output).shape[-1].fixed_value * prod(dispatch.semantic_attrs.get("output_lanes", ()))
    if params.get("verify_m8"):
        packed_k = params.get("verify_q8_input_k")
        if packed_k and k.fixed_value != packed_k // 32 * 36:
            raise ArtifactError("Invalid packed eight-row Q8_1 activation size.")
        _verify_q6_m8(raw, index, request, phase_count, rows, width, packed_k or k.fixed_value,
                           prepared=bool(packed_k), q8_output=params.get("verify_q8_output") is not None,
                           token_quads=params.get("verify_q8_token_quads", False),
                           paired=dispatch.semantic_attrs.get("paired_swiglu", False))
        return
    if not q6 and phase_count == 2 and hc8_verify_split_k(module.metadata, rows, width, k.fixed_value):
        recipe = TaskLaunchRecipe(-(-(8 * width) // 128), 1, "ordinary")
        grid = (-(-width // HC8_VERIFY_TILE[1]), HC8_VERIFY_SPLITS, 1)
        split, compute = _verify_ordered_prefill_phase(
            raw, index, {**request, "launch_recipe": recipe.to_data()}, phase_count, "split", grid, warps,
        )
        if (split.get("compile_options") is not None or compute.get("compile_options") is not None
                or compute["requires_grid_wide_sync"] or tuple(compute["grid"]) != recipe.grid_upper_bound
                or plain_package_value(compute.get("launch_recipe")) != recipe.to_data()):
            raise ArtifactError("HC8 split-K projection differs from its verified schedule.")
        return
    paired = dispatch.semantic_attrs.get("paired_swiglu", False)
    tile = q6_k_prefill_tile(width, k.fixed_value, paired) if q6 else hc8_prefill_tile(
        width, k.fixed_value, affine=rows.maximum >= 256 and request["num_warps"] == 8,
    )
    recipe = prefill_projection_recipe(rows, width, tile, paired)
    tuned_request = {**request, "launch_recipe": recipe.to_data()}
    if not q6 and phase_count == 1:
        spec = raw[index]
        for alt_tile in (HC8_TILE, (64, 64, 128), (32, 256, 64)):
            previous = prefill_projection_recipe(rows, width, alt_tile)
            if plain_package_value(spec.get("launch_recipe")) == previous.to_data():
                recipe = previous
                tuned_request = {**request, "launch_recipe": recipe.to_data()}
                break
        if (spec.get("entry_symbol") != request["symbol"] or spec["requires_grid_wide_sync"]
                or tuple(spec["grid"]) != recipe.grid_upper_bound):
            raise ArtifactError("HC8 fused projection differs from its verified schedule.")
        _verify_dynamic_grid(spec, tuned_request)
        return

    prepare_index = index if raw[index].get("entry_symbol") == f'{request["symbol"]}_unpack' else index - 1
    hc8_tasks = width if packed_hc8_k else hc8_unpack_tasks(rows.maximum, width)
    if (not q6 and hc8_affine_projection(width, k.fixed_value)
            and 0 <= prepare_index < len(raw) - 1
            and tuple(raw[prepare_index]["grid"]) == (hc8_tasks, 1, 1)):
        _verify_ordered_prefill_phase(
            raw, index, tuned_request, phase_count, "unpack", hc8_tasks, 8,
        )
        if tuple(raw[prepare_index + 1]["grid"]) != recipe.grid_upper_bound:
            raise ArtifactError("HC8 affine compute grid differs from its verified task recipe.")
        return
    tuned_tasks = q6_k_unpack_tasks(rows.maximum, width, k.fixed_value, paired) if q6 else None
    unpack_recipe = (_direct_unpack_recipe(raw[prepare_index], dispatch, rows, width, k.fixed_value, paired)
                     if q6 and 0 <= prepare_index < len(raw) - 1 else None)
    if (q6 and 0 <= prepare_index < len(raw) - 1
            and (unpack_recipe or tuple(raw[prepare_index]["grid"]) == (tuned_tasks, 1, 1))):
        accepted_tiles = (tile, Q6_K_TILE)
        if not paired and width >= 2048 and k.fixed_value >= 2048:
            accepted_tiles += ((64, 64, 64),)
        for accepted_tile in accepted_tiles:
            accepted = prefill_projection_recipe(rows, width, accepted_tile, paired)
            if plain_package_value(raw[prepare_index + 1].get("launch_recipe")) == accepted.to_data():
                actual_warps = raw[prepare_index + 1].get("num_warps")
                compute_warps = (
                    actual_warps
                    if accepted_tile in ((128, 128, 128), (64, 128, 64)) and actual_warps in (request["num_warps"], 8)
                    else request["num_warps"]
                )
                _verify_ordered_prefill_phase(
                    raw, index, {**request, "num_warps": compute_warps, "launch_recipe": accepted.to_data()},
                    phase_count, "unpack", tuned_tasks, warps, prepare_recipe=unpack_recipe,
                )
                if tuple(raw[prepare_index + 1]["grid"]) != accepted.grid_upper_bound:
                    raise ArtifactError("Q6_K compute grid differs from its verified task recipe.")
                return
    _verify_ordered_prefill_phase(raw, index, request, phase_count, "unpack", legacy_tasks, warps)


def _direct_unpack_recipe(launch, dispatch, rows, width, k, paired):
    if "launch_recipe" not in launch or not any(
        work.name == "dense_value" and work.type.dtype.value == "uint8" and work.type.rank == 2
        and work.type.shape[0] == rows and work.type.shape[1].fixed_value == q6_k_affine_row_bytes(k)
        for work in dispatch.workspaces
    ):
        return None
    recipe = q6_k_direct_unpack_recipe(rows, width, k, paired)
    return recipe if plain_package_value(launch["launch_recipe"]) == recipe.to_data() else None


def _verify_q6_m8(
    raw, index, request, phase_count, rows, width, k, *, prepared=False, q8_output=False, token_quads=False,
    paired=False,
):
    from flagmega.abi.programs.checks.structured_validation import _verify_ordered_prefill_phase
    from flagmega.abi.programs.validation import _verify_dynamic_grid

    if not is_bounded_rows(rows, max_rows=MAX_SMALL_T) or k % 512:
        raise ArtifactError("Q6_K verification requires bounded activation rows and paired K256 blocks.")
    tile = 32 if q8_output else 8 if width >= 1024 else 4
    warps = 8 if q8_output else 4
    token_tiles = 2 if token_quads else 1
    _, _, maxnreg = q6_k_m8_tuning(width, k, paired)
    if prepared:
        spec = raw[index]
        recipe = TaskLaunchRecipe(ceil_div(rows, 8) * (token_tiles * -(-width // tile)), 1, "ordinary")
        if (phase_count != 1 or spec.get("entry_symbol") != request["symbol"] or spec["num_warps"] != warps
                or spec["requires_grid_wide_sync"] or spec.get("compile_options") is not None
                or spec.get("maxnreg") not in (None, maxnreg)
                or tuple(spec["grid"]) != recipe.grid_upper_bound
                or plain_package_value(spec.get("launch_recipe")) != recipe.to_data()):
            raise ArtifactError("Invalid prepared eight-row Q6_K projection launch.")
        _verify_dynamic_grid(spec, {**request, "launch_recipe": recipe.to_data()})
        return
    first = index if raw[index].get("entry_symbol") == f'{request["symbol"]}_prepare' else max(0, index - 1)
    # Previously published checkpoints used a CTA per token in the prepare grid.
    legacy = tuple(raw[first]["grid"]) == (k // 128, 8, 1)
    tile = 4 if legacy else tile
    recipe = TaskLaunchRecipe(ceil_div(rows, 8) * (token_tiles * -(-width // tile)), 1, "ordinary")
    request = {**request, "num_warps": warps, "launch_recipe": recipe.to_data()}
    prepare, compute = _verify_ordered_prefill_phase(
        raw, index, request, phase_count, "prepare", (k // 128, 8 if legacy else -(-rows.maximum // 8), 1), 4,
    )
    if (prepare.get("compile_options") != ({"enable_fp_fusion": False} if legacy else None)
            or compute.get("compile_options") is not None or compute.get("maxnreg") not in (None, maxnreg)
            or tuple(compute["grid"]) != recipe.grid_upper_bound or compute["requires_grid_wide_sync"]
            or plain_package_value(compute.get("launch_recipe")) != recipe.to_data()):
        raise ArtifactError("Q6_K verification differs from its typed projection schedule.")


def _projection_rows(module, call):
    return tensor_of(module.node_map[module.node_map[call].inputs[0]].type).shape[0]


def _verify_hc8_m8(raw, index, request, phase_count, tile_n, token_tile, rows):
    from flagmega.abi.programs.checks.structured_validation import _verify_ordered_prefill_phase
    from flagmega.abi.programs.validation import _verify_dynamic_grid

    if phase_count == 1:
        spec = raw[index]
        recipe = TaskLaunchRecipe(ceil_div(rows, 8) * (2048 // tile_n * (8 // token_tile)), 1, "ordinary")
        if (spec.get("entry_symbol") != request["symbol"] or spec["requires_grid_wide_sync"]
                or tuple(spec["grid"]) != recipe.grid_upper_bound or spec.get("compile_options") is not None
                or plain_package_value(spec.get("launch_recipe")) != recipe.to_data()):
            raise ArtifactError("HC8 verification differs from its typed projection schedule.")
        _verify_dynamic_grid(spec, {**request, "launch_recipe": recipe.to_data()})
        return
    # Accept the original prepare/compute projection when refreshing a saved artifact.
    prepare, compute = _verify_ordered_prefill_phase(raw, index, request, phase_count, "prepare", (8, 1, 1), 4)
    if (prepare.get("compile_options") != {"enable_fp_fusion": False}
            or tuple(compute["grid"]) != (512, 1, 1) or compute["requires_grid_wide_sync"]
            or plain_package_value(compute.get("launch_recipe")) != plain_package_value(request.get("launch_recipe"))):
        raise ArtifactError("HC8 verification differs from its typed projection schedule.")


def _verify_hc8_pre_mix(
    raw, index, request, phase_count, rows, tile_n=32, token_tile=8, *, packed_schedule=False, token_rows,
):
    from flagmega.abi.programs.validation import _invocation_key, _verify_dynamic_grid

    parent = request["symbol"]
    groups = -(-token_rows.maximum // 8)
    phases = hc8_pre_mix_phases(rows, tile_n, token_tile, packed_schedule=packed_schedule, groups=groups)
    symbols = [parent + suffix for suffix, *_ in phases]
    entry = raw[index].get("entry_symbol")
    first = index - symbols.index(entry) if entry in symbols else -1
    launches = raw[first:first + len(phases)] if first >= 0 else ()
    if phase_count != len(phases) or [launch.get("entry_symbol") for launch in launches] != symbols:
        raise ArtifactError("HC8 pre-mix requires ordered normalization, down and collapse launches.")
    if launches[1].get("launch_recipe") is None:
        # Existing artifacts used a fixed three-dimensional down launch.
        recipes = (None, None, TaskLaunchRecipe(phases[-1][1][0], 1, "ordinary"))
    else:
        recipes = hc8_pre_mix_recipes(token_rows, rows, tile_n, token_tile)
    for launch, (_, grid, warps, options), recipe in zip(launches, phases, recipes, strict=True):
        grid = recipe.grid_upper_bound if recipe else grid
        raw_recipe = recipe.to_data() if recipe else None
        if (_invocation_key(launch) != _invocation_key(raw[index]) or launch["requires_grid_wide_sync"]
                or tuple(launch["grid"]) != grid or launch["num_warps"] != warps
                or launch.get("compile_options") != options
                or plain_package_value(launch.get("launch_recipe")) != raw_recipe):
            raise ArtifactError("HC8 pre-mix launch differs from its typed schedule.")
        _verify_dynamic_grid(launch, {"launch_recipe": raw_recipe})


def _wy_parameters(request, selected, platform):
    if platform != _STRUCTURED_GPU_PLATFORM or len(request["calls"]) != 1:
        return None
    params = selected.get(request["calls"][0], {})
    return params if params.get("variant") == CHUNKED_WY and params.get("wy_chunk_recipe") else None


def _verify_chunked_wy(raw, index, request, phase_count, params, verified_end):
    from flagmega.abi.programs.prefill_projection import wy_subchunks
    from flagmega.abi.programs.validation import _invocation_key, _verify_dynamic_grid

    if index < verified_end:
        return verified_end
    schedule = tuple(wy_subchunks(request["symbol"], params))
    symbols = tuple(symbol for _, symbol, _, _ in schedule)
    entry = raw[index].get("entry_symbol")
    first = index - symbols.index(entry) if entry in symbols else -1
    launches = raw[first:first + len(schedule)] if first >= 0 else ()
    if phase_count != len(schedule) or tuple(phase.get("entry_symbol") for phase in launches) != symbols:
        raise ArtifactError("Chunked WY launches must follow each ordered prepare, update, finish group.")
    for launch, (phase, _, recipe, _) in zip(launches, schedule, strict=True):
        if (_invocation_key(launch) != _invocation_key(raw[index])
                or launch["requires_grid_wide_sync"] or launch["num_warps"] != request["num_warps"]
                or tuple(launch["grid"]) != recipe.grid_upper_bound):
            raise ArtifactError("Chunked WY launch differs from its typed schedule.")
        if phase == "update" and "wy_subchunk_tokens" not in params:
            _verify_dynamic_grid(launch, {})
        else:
            _verify_dynamic_grid(launch, {"launch_recipe": recipe.to_data()})
    return first + len(schedule)


def _verify_prefill_cache_update(raw, index, request, phase_count, module=None):
    # Publish the old base and any length advance before writing cache rows.
    from flagmega.abi.programs.checks.structured_validation import _verify_ordered_prefill_phase
    from flagmega.abi.programs.validation import _invocation_key, _verify_dynamic_grid

    if phase_count == 1 and module is not None:
        from flagmega.ir.schemas.states.speculative_verify import INDEX_TRACE_LAYOUT, split_verify_trace

        node = module.node_map[request["calls"][0]]
        _, trace = split_verify_trace(module.node_map[node.inputs[1]].type, INDEX_TRACE_LAYOUT)
        params = kernel_dispatch_for_call(module, node).microkernel.parameters
        from flagmega.ir.schemas.states.paged_attention import paged_attention_state_config_from_type

        config = paged_attention_state_config_from_type(node.type)
        parallel = params.get("verify_parallel_rows")
        tasks = tensor_of(module.node_map[node.inputs[0]].type).shape[0].maximum if parallel else 1
        if (params.get("transactional_verify") and (trace or (parallel and config.cache_dtype.value == "uint8"))
                and tuple(raw[index]["grid"]) == (tasks, 1, 1)
                and raw[index]["num_warps"] == request["num_warps"]
                and not raw[index]["requires_grid_wide_sync"] and raw[index]["entry_symbol"] == request["symbol"]):
            _verify_dynamic_grid(raw[index], request)
            return
    if phase_count == 3 and module is not None:
        from flagmega.ir.schemas.states.paged_attention import paged_attention_state_config_from_type

        node = module.node_map[request["calls"][0]]
        config = paged_attention_state_config_from_type(module.node_map[node.inputs[1]].type)
        if config.pooled_ratio is not None:
            parent = request["symbol"]
            symbols = (f"{parent}_metadata", parent, f"{parent}_tail")
            entry = raw[index].get("entry_symbol")
            first = index - symbols.index(entry) if entry in symbols else -1
            phases = raw[first:first + 3] if first >= 0 else ()
            if len(phases) != 3 or tuple(p.get("entry_symbol") for p in phases) != symbols:
                raise ArtifactError("Pooled prefill cache update requires three ordered launches.")
            for phase in phases:
                if (_invocation_key(phase) != _invocation_key(raw[index])
                        or phase["requires_grid_wide_sync"] or phase["num_warps"] != request["num_warps"]):
                    raise ArtifactError("Pooled prefill cache update differs from its typed schedule.")
            if tuple(phases[0]["grid"]) != (1, 1, 1) or tuple(phases[2]["grid"]) != (1, 1, 1):
                raise ArtifactError("Pooled prefill metadata/tail grid must be [1, 1, 1].")
            _verify_dynamic_grid(phases[0], {})
            _verify_dynamic_grid(phases[1], request)
            _verify_dynamic_grid(phases[2], {})
            return
    _verify_ordered_prefill_phase(raw, index, request, phase_count, "metadata", 1, request["num_warps"])


def _is_paged_flash_union(request, selected, platform, module):
    if platform != _STRUCTURED_GPU_PLATFORM or len(request["calls"]) != 1:
        return False
    params = selected.get(request["calls"][0], {})
    if params.get("family") != "dsa_paged_attention" or params.get("variant") != PAGED_FLASH:
        return False
    from flagmega.ir.schemas.states.paged_attention import paged_attention_state_config_from_type

    node = module.node_map[request["calls"][0]]
    return paged_attention_state_config_from_type(module.node_map[node.inputs[2]].type).max_sequence_length > 2048


def _verify_transactional_flash(raw, index, request, phase_count, tokens, splits):
    from flagmega.abi.programs.validation import _invocation_key, _verify_dynamic_grid
    from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe

    parent = request["symbol"]
    if not splits:
        phase = raw[index]
        if (phase_count != 1 or phase.get("entry_symbol") != parent
                or phase["requires_grid_wide_sync"] or phase["num_warps"] != 8):
            raise ArtifactError("Transactional flash requires one ordered per-query launch.")
        _verify_dynamic_grid(phase, request)
        return
    symbols = (f"{parent}_kv_partials", parent)
    if phase_count == 3:
        symbols = (f"{parent}_kv_maximum", *symbols)
    entry = raw[index].get("entry_symbol")
    first = index - symbols.index(entry) if entry in symbols else -1
    phases = raw[first:first + len(symbols)] if first >= 0 else ()
    if (splits != 8 or phase_count != len(symbols) or tuple(p.get("entry_symbol") for p in phases) != symbols
            or any(_invocation_key(p) != _invocation_key(raw[index]) or p["requires_grid_wide_sync"]
                   or p["num_warps"] != 8 for p in phases)):
        raise ArtifactError("Split-KV verify requires ordered per-query launches.")
    recipe = TaskLaunchRecipe(tokens * (2 * splits), 1, "ordinary").to_data()
    for phase in phases[:-1]:
        _verify_dynamic_grid(phase, {"launch_recipe": recipe})
    _verify_dynamic_grid(phases[-1], request)


def _verify_paged_flash_union(raw, index, request, phase_count, module, params):
    from flagmega.abi.programs.validation import _invocation_key, _verify_dynamic_grid
    from flagmega.ir import ceil_div
    from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe

    parent = request["symbol"]
    node = module.node_map[request["calls"][0]]
    tokens = tensor_of(module.node_map[node.inputs[0]].type).shape[0]
    if params.get("verify_query_rows") and not tokens.is_fixed:
        _verify_transactional_flash(raw, index, request, phase_count, tokens, params.get("verify_kv_splits"))
        return
    dense_tile = params.get("dense_query_tile", 0)
    if dense_tile and (dense_tile != 8 or tokens.maximum < 256):
        raise ArtifactError("Invalid dense paged flash schedule.")
    has_dense = bool(dense_tile)
    symbols = (f"{parent}_union",)
    if has_dense:
        symbols += (f"{parent}_dense",)
    per_query = params.get("prefill_query_start")
    paired = params.get("prefill_pair_start")
    if paired is not None:
        if paired != 8192 or per_query != 32768:
            raise ArtifactError("Invalid paired-query prefill schedule.")
        symbols += _sparse_prefill_symbols(parent, params)
    if per_query is not None:
        if per_query != 32768 or not has_dense:
            raise ArtifactError("Invalid per-query prefill schedule.")
        symbols += (f"{parent}_prefill_query",)
    symbols += (parent,)
    entry = raw[index].get("entry_symbol")
    first = index - symbols.index(entry) if entry in symbols else -1
    phases = raw[first:first + len(symbols)] if first >= 0 else ()
    if phase_count != len(symbols) or tuple(p.get("entry_symbol") for p in phases) != symbols:
        raise ArtifactError("Sparse union flash attention requires its ordered launches.")
    union_recipe = TaskLaunchRecipe(ceil_div(tokens, 4), 1, "ordinary").to_data()
    if (any(_invocation_key(phase) != _invocation_key(raw[index]) or phase["requires_grid_wide_sync"]
            for phase in phases)
            or phases[0]["num_warps"] != 8 or phases[-1]["num_warps"] not in (4, 8)):
        raise ArtifactError("Sparse union flash launch differs from its typed schedule.")
    _verify_dynamic_grid(phases[0], {"launch_recipe": union_recipe})
    if has_dense:
        dense_recipe = TaskLaunchRecipe(ceil_div(tokens, dense_tile) * 2, 1, "ordinary").to_data()
        if phases[1]["num_warps"] != 8:
            raise ArtifactError("Dense flash launch differs from its typed schedule.")
        _verify_dynamic_grid(phases[1], {"launch_recipe": dense_recipe})
    if paired is not None:
        _verify_sparse_prefill_groups(phases, tokens, params.get("prefill_quad_cap"))
    if per_query is not None:
        if phases[-2]["num_warps"] != 4:
            raise ArtifactError("Per-query prefill launch differs from its typed schedule.")
        recipe = TaskLaunchRecipe(tokens * 2, 1, "ordinary").to_data()
        _verify_dynamic_grid(phases[-2], {"launch_recipe": recipe})
    _verify_dynamic_grid(phases[-1], request)


def _sparse_prefill_symbols(parent, params):
    pair = (f"{parent}_union_pair", f"{parent}_core_pair")
    cap = params.get("prefill_quad_cap")
    if not cap:
        return pair
    if cap not in (960, 1024) or not params.get("prefill_pair_overflow_fallback"):
        raise ArtifactError("Invalid capped four-query prefill schedule.")
    return (f"{parent}_union_quad", f"{parent}_core_quad", *pair)


def _verify_sparse_prefill_groups(phases, tokens, quad_cap):
    from flagmega.abi.programs.validation import _verify_dynamic_grid
    from flagmega.ir import ceil_div

    pair = ceil_div(tokens, 2)
    groups = ((phases[-4], pair, 8), (phases[-3], pair * 2, 4))
    if quad_cap:
        quad = ceil_div(tokens, 4)
        groups += ((phases[-6], quad, 4), (phases[-5], quad * 2, 4))
    for launch, tasks, warps in groups:
        if launch["num_warps"] != warps or launch.get("compile_options") != {"num_stages": 1}:
            raise ArtifactError("Sparse prefill group differs from its typed schedule.")
        recipe = TaskLaunchRecipe(tasks, 1, "ordinary").to_data()
        _verify_dynamic_grid(launch, {"launch_recipe": recipe})
    if phases[-1]["num_warps"] != 4 or phases[-1].get("compile_options") != {"num_stages": 1}:
        raise ArtifactError("Four-query prefill launch differs from its typed schedule.")
