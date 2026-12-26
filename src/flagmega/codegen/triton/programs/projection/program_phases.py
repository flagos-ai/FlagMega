# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Program phases."""

from collections import Counter

from flagmega.abi.formats.q8_0.schedule import q8_k256_tile as q8_k256_tile
from flagmega.abi.programs.contracts import KERNEL_PROGRAM_DAG_SCHEMA as KERNEL_PROGRAM_DAG_SCHEMA
from flagmega.abi.programs.launch import target_kernel_programs as target_kernel_programs
from flagmega.dialects.hardware.nvidia.sm120.ops.projection_geometry import (
    int8_gemv_task_geometry as int8_gemv_task_geometry,
)
from flagmega.dialects.hardware.nvidia.sm120.ops.projection_geometry import nvfp4_gemv_schedule as nvfp4_gemv_schedule
from flagmega.dialects.hardware.nvidia.sm120.ops.projection_geometry import (
    nvfp4_gemv_task_geometry as nvfp4_gemv_task_geometry,
)
from flagmega.errors import CodegenError
from flagmega.ir.formats.block_formats import (
    iq4_schedule_supports_k as iq4_schedule_supports_k,
)
from flagmega.ir.formats.block_formats import (
    q5_v4_geometry_supports_k as q5_v4_geometry_supports_k,
)
from flagmega.ir.schemas.launch_geometry import is_register_budget as is_register_budget


def _expand_phased_programs(programs, streams, module, launches, architecture):
    from flagmega.codegen.triton.programs.projection.program_update_phases import (
        _expand_ascend_vocab_phases,
        _expand_gdn_recurrent_phases,
        _expand_greedy_sample_phases,
        _expand_prefill_cache_update,
        _expand_qsa_phases,
        _expand_whole_head_phases,
    )
    from flagmega.codegen.triton.renderers.matmul.platforms.nvidia.sm90.pdl_gemv import (
        expand_rms_lm_head_argmax_phases,
    )

    cache_layout = (module.metadata.get("expert_bank", {}).get("nvfp4")
                    if streams is None and "kernel_program_execution" in module.metadata
                    and module.metadata.get("nvfp4_expert_cache") is True else None)
    full_k_down = module.metadata.get("nvfp4_routed_full_k") is True
    overlap_hits = module.metadata.get("sm120_nvfp4_overlap_hits") is True
    if any(_is_phased_greedy_sample(program) or any(
            call.get("phased_whole_head") or call.get("phased_qsa") or call.get("corex_dsa_phased")
            or call.get("int8_plane_screen") or call.get("pooled_prefill") or call.get("pooled_decode")
            or call.get("ascend_split_k_vocab") or call.get("routed_partials") or call.get("grouped_phases")
            or call.get("swiglu_split_k") or call.get("gdn_split_v") or call.get("family") == "sm90_pdl_gemv"
            for call in program["render_calls"])
           or cache_layout is not None and any(
               "nvfp4_cache_top_k" in call for call in program["render_calls"])
           or full_k_down and any(call["family"] == "routed_experts_nvfp4_down"
                                  for call in program["render_calls"])
           or overlap_hits and any(call["family"] in ("routed_experts_nvfp4_gate_up", "routed_experts_nvfp4_down")
                                   for call in program["render_calls"])
           for program in programs):
        if streams is not None or "kernel_program_execution" not in module.metadata:
            raise CodegenError("Phased kernels require serial structured program execution.")
        from flagmega.codegen.triton.renderers.attention.dsa import expand_corex_dsa_phases
        from flagmega.codegen.triton.renderers.moe.routed import expert_cache_phases
        from flagmega.codegen.triton.renderers.moe.routed_grouped import expand_grouped

        expanded = [
            phase
            for program, launch in zip(programs, launches, strict=True)
            for head_program, head_launch in _expand_whole_head_phases(program, launch)
            for qsa_program, qsa_launch in _expand_qsa_phases(head_program, head_launch)
            for dsa_program, dsa_launch in expand_corex_dsa_phases(qsa_program, qsa_launch)
            for greedy_program, greedy_launch in _expand_greedy_sample_phases(dsa_program, dsa_launch)
            for vocab_program, vocab_launch in _expand_ascend_vocab_phases(greedy_program, greedy_launch)
            for routed_program, routed_launch in _expand_routed_bank_phases(vocab_program, vocab_launch)
            for swiglu_program, swiglu_launch in _expand_swiglu_phases(routed_program, routed_launch)
            for recurrent_program, recurrent_launch in _expand_gdn_recurrent_phases(swiglu_program, swiglu_launch)
            for screen_program, screen_launch in _expand_int8_head_phases(
                recurrent_program, recurrent_launch, module.metadata.get("sm120_decode_tuning"))
            for cache_program, cache_launch in expert_cache_phases(
                screen_program, screen_launch, cache_layout, full_k_down,
                module.metadata.get("sm120_nvfp4_overlap_gather") is True,
                overlap_hits, module.metadata.get("nvfp4_dynamic_slots"), "nvfp4_cache_victims" in module.metadata,
                module.metadata.get("sm120_decode_tuning"))
            for grouped_program, grouped_launch in expand_grouped(cache_program, cache_launch)
            for phase in expand_rms_lm_head_argmax_phases(grouped_program, grouped_launch)
        ]
        programs, launches = (list(values) for values in zip(*expanded, strict=True))
    if any(call.get("prefill_cache_update") for program in programs for call in program["render_calls"]):
        if streams is not None:
            raise CodegenError("Prefill cache update phases require ordered program launches.")
        expanded = [
            phase for program, launch in zip(programs, launches, strict=True)
            for phase in _expand_prefill_cache_update(program, launch)
        ]
        programs, launches = (list(values) for values in zip(*expanded, strict=True))
    if any(call.get("has_union_sparse") for program in programs for call in program["render_calls"]):
        from flagmega.codegen.triton.renderers.attention.phased_qsa import expand_sm120_paged_flash

        if streams is not None:
            raise CodegenError("SM120 sparse union flash attention requires ordered program launches.")
        expanded = [
            phase for program, launch in zip(programs, launches, strict=True)
            for phase in expand_sm120_paged_flash(program, launch)
        ]
        programs, launches = (list(values) for values in zip(*expanded, strict=True))
    if any(call.get("variant") == "sm120_chunked_wy" for program in programs
           for call in program["render_calls"]):
        if streams is not None:
            raise CodegenError("SM120 chunked WY requires ordered program launches.")
        expanded = [
            phase for program, launch in zip(programs, launches, strict=True)
            for phase in _expand_sm120_wy(program, launch)
        ]
        programs, launches = (list(values) for values in zip(*expanded, strict=True))
    if any(call.get("hc8_pre_mix_rows") for program in programs for call in program["render_calls"]):
        if streams is not None:
            raise CodegenError("SM120 HC8 pre-mix requires ordered program launches.")
        from flagmega.codegen.triton.renderers.residual.hc_pre import expand_hc8_pre_mix

        expanded = [
            phase for program, launch in zip(programs, launches, strict=True)
            for phase in expand_hc8_pre_mix(program, launch)
        ]
        programs, launches = (list(values) for values in zip(*expanded, strict=True))
    if any(call.get("prefill_recipe")
           for program in programs for call in program["render_calls"]):
        if streams is not None:
            raise CodegenError("SM120 prefill projections require ordered program launches.")
        from flagmega.codegen.triton.renderers.quantized.block_fp8.matmul import (
            expand_sm120_prefill_projection,
        )

        expanded = [
            phase for program, launch in zip(programs, launches, strict=True)
            for phase in expand_sm120_prefill_projection(program, launch)
        ]
        programs, launches = (list(values) for values in zip(*expanded, strict=True))
    if architecture == "sm120" and "kernel_program_execution" in module.metadata:
        tiled = [_tile_prefill_slice(program, launch) for program, launch in zip(programs, launches, strict=True)]
        programs, launches = (list(values) for values in zip(*tiled, strict=True))
    return programs, launches


def _tile_prefill_slice(program, launch):
    from flagmega.abi.programs.prefill_projection import prefill_slice_recipe

    calls = program["render_calls"]
    if (len(calls) != 1 or calls[0]["family"] != "slice" or not calls[0].get("tile_task")
            or len(program["entry_events"]) != 1 or program["device_functions"]
            or program["pipeline_schedule"] is not None or launch["requires_grid_wide_sync"]):
        return program, launch
    recipe = prefill_slice_recipe(launch.get("launch_recipe"))
    if recipe is None:
        return program, launch
    geometry = {"grid": list(recipe.grid_upper_bound)}
    return ({**program, **geometry, "render_calls": [{**calls[0], "tile": recipe.tile_size}]},
            {**launch, **geometry, "launch_recipe": recipe.to_data()})


def _expand_sm120_wy(program, launch):
    from flagmega.abi.programs.prefill_projection import wy_subchunks as sm120_wy_subchunks

    calls = program["render_calls"]
    if not any(call.get("variant") == "sm120_chunked_wy" for call in calls):
        yield program, launch
        return
    if (len(calls) != 1 or len(program["entry_events"]) != 1 or program["device_functions"]
            or program["pipeline_schedule"] is not None or launch["requires_grid_wide_sync"]):
        raise CodegenError("SM120 chunked WY requires one isolated recurrent call.")
    call, = calls
    parent = program["symbol"]
    parameters = call["parameters"]
    limit = parameters.get("wy_subchunk_tokens")
    for phase, symbol, recipe, start in sm120_wy_subchunks(parent, parameters):
        geometry = {"symbol": symbol, "grid": list(recipe.grid_upper_bound)}
        phase_launch = {**launch, **geometry}
        phase_launch.pop("launch_recipe", None)
        phase_launch.pop("task_owner_partition", None)
        if phase != "update" or limit is not None:
            phase_launch["launch_recipe"] = recipe.to_data()
        rows = {"wy_start": start, "wy_limit": limit} if limit is not None else {}
        yield ({**program, **geometry, "phased_parent": parent,
                "render_calls": [{**call, **rows, "wy_phase": phase}]}, phase_launch)


def _reuse_screened_candidates(programs, launches):
    entries = {p["symbol"]: i for i, p in enumerate(programs)}
    launch_counts = Counter(launch["entry_symbol"] for launch in launches)
    for index in range(1, len(launches)):
        before, after = launches[index - 1:index + 1]
        if (before["call_path"] or after["call_path"] or launch_counts[after["entry_symbol"]] != 1
                or before["invocation_kind"] != "program" or after["invocation_kind"] != "program"
                or before["argument_bindings"] != after["argument_bindings"]):
            continue
        producer = programs[entries[before["entry_symbol"]]]
        consumer_index = entries[after["entry_symbol"]]
        consumer = programs[consumer_index]
        producer_calls, consumer_calls = producer["render_calls"], consumer["render_calls"]
        if len(producer_calls) != 1 or len(consumer_calls) != 1:
            continue
        head, = producer_calls
        sample, = consumer_calls
        if (head.get("screen_phase") not in ("refine", "refine3") or sample["family"] != "greedy_sample"
                or sample["variant"] != "distributed_argmax" or not sample["single_owner"]
                or len(consumer["entry_events"]) != 1 or consumer["device_functions"]
                or consumer["pipeline_schedule"] is not None or launches[index]["requires_grid_wide_sync"]
                or launches[index]["grid"] != [1, 1, 1]
                or sample["batch_capacity"] != 1 or sample["result_capacity"] != 1
                or head["result"] != sample["logits"] or head["local_n_capacity"] != sample["vocab_size"]):
            continue
        # Direct consecutive invocations share the same physical frame.
        # Greedy writes only its scalar result and leaves the head workspace live.
        bounds = head["int8_plane_screen"]
        programs[consumer_index] = {**consumer, "num_warps": 1, "render_calls": [
            {**sample, "screened_candidates": bounds.get("final_candidates", bounds["candidates"]),
             "screened_count": bounds.get("final_count", bounds["count"])},
        ]}
        launches[index] = {**launches[index], "num_warps": 1}


def _tile_decode_elementwise(program, launch, *, tile_gdn_convolution):
    calls = program["render_calls"]
    if (len(calls) != 1 or len(program["entry_events"]) != 1 or program["device_functions"]
            or program["pipeline_schedule"] is not None or launch["requires_grid_wide_sync"]
            or launch.get("program_kind") != "ordinary"
            or launch.get("execution_mesh", {}).get("shape") != [1]):
        return program, launch
    call, = calls
    partition = launch.get("task_owner_partition")
    if (call["family"] == "block_fp8" and call.get("int8_weight_only") and call["local_m"] == 1
            and call["k"] == 2048 and call["local_n_capacity"] in (2048, 8192)
            and call["parameters"].get("int8_reuse_rows") and partition is not None
            and launch["num_warps"] == 1):
        width = call["local_n_capacity"]
        tile, warps = 8, 2
        tasks = width // tile
        geometry = {"grid": [tasks, 1, 1], "num_warps": warps}
        return ({**program, **geometry, "tasks_per_owner": tasks,
                 "render_calls": [{**call, "int8_preserve_k_fold": True}]},
                {**launch, **geometry, "task_owner_partition": {**partition, "tasks_per_owner": tasks}})
    if launch["grid"] != [1, 1, 1]:
        return program, launch
    if tile_gdn_convolution and call["family"] == "gdn_convolution" and call["variant"] == "persistent":
        width = call["local_capacity"]
        flag = "channel_tile_cta"
    elif call["family"] == "hyper_inject" and call["variant"] == "local":
        width = call["local_width"]
        flag = "element_tile_cta"
    else:
        return program, launch
    if call["tokens"] != 1 or width < 2048:
        return program, launch
    tile = 256
    geometry = {"grid": [-(-width // tile), 1, 1]}
    return ({**program, **geometry, "render_calls": [{**call, "tile": tile, flag: True}]},
            {**launch, **geometry})


def _is_phased_greedy_sample(program):
    calls = program["render_calls"]
    return (
        program.get("tasks_per_owner", 1) > 1
        and len(calls) == 1
        and calls[0]["family"] == "greedy_sample"
        and calls[0]["variant"] == "distributed_argmax"
    )


def _expand_int8_head_phases(program, launch, cascade=False):
    calls = program["render_calls"]
    if not any(call.get("int8_plane_screen") for call in calls):
        yield program, launch
        return
    if (len(calls) != 1 or len(program["entry_events"]) != 1 or program["device_functions"]
            or program["pipeline_schedule"] is not None or launch["requires_grid_wide_sync"]
            or launch.get("program_kind") != "ordinary" or "launch_recipe" in launch):
        raise CodegenError("INT8 head screening requires one isolated ordinary projection.")
    call, = calls
    parent, n = program["symbol"], call["local_n_capacity"]
    dp4a3 = call.get("int8_plane_screen_layout") == "dp4a_3_3_2"
    tighten_ctas, compact_ctas, seeded = (128 if dp4a3 else 256), -(-n // 1024), cascade == "seeded"
    if dp4a3 and seeded:
        phases = (
            ("prep_x", 1, 2), ("screen3", n // 8, 8), ("select_seeds", compact_ctas, 4),
            ("seed3", -(-compact_ctas // 8), 8), ("threshold", 1, 1), ("compact", compact_ctas, 4),
            ("tighten6", tighten_ctas, 8), ("tightened_threshold", 1, 4), ("compact_final", compact_ctas, 4),
            ("refine3", 32, 8),
        )
    elif seeded:
        phases = (
            ("screen", n // 8, 2), ("select_seeds", compact_ctas, 4), ("seed", -(-compact_ctas // 8), 2),
            ("threshold", 1, 1), ("compact", compact_ctas, 4), ("tighten", tighten_ctas, 2),
            ("tightened_threshold", 1, 4), ("compact_final", compact_ctas, 4), ("refine", 64, 2),
        )
    else:
        tail = (("tighten", tighten_ctas, 2), ("tightened_threshold", 1, 4), ("refine", 256, 2))
        phases = (
            ("screen", n // 8, 2), ("max", call["screen_partial_size"], 4),
            ("threshold", 1, 1), ("compact", compact_ctas, 4), *(tail if cascade else (("refine", 64, 2),)),
        )
    for phase, grid, warps in phases:
        symbol = parent if phase in ("screen", "screen3") else f"{parent}_{phase}"
        geometry = {"symbol": symbol, "grid": [grid, 1, 1], "num_warps": warps}
        phase_launch = {**launch, **geometry}
        phase_launch.pop("task_owner_partition", None)
        yield ({**program, **geometry, "phased_parent": parent, "tasks_per_owner": 1,
                "render_calls": [{**call, "screen_phase": phase,
                                  **({"screen_tighten_ctas": tighten_ctas} if cascade else {}),
                                  **({"screen_seed_count": compact_ctas} if seeded else {}),
                                  "screen_refine_ctas": grid if phase in ("refine", "refine3") else 0}]}, phase_launch)


def _expand_routed_bank_phases(program, launch):
    from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe

    calls = program["render_calls"]
    if not any(call.get("routed_partials") for call in calls):
        yield program, launch
        return
    if (
        len(calls) != 1
        or len(program["entry_events"]) != 1
        or program["device_functions"]
        or program["pipeline_schedule"] is not None
        or launch["requires_grid_wide_sync"]
        or launch.get("program_kind") != "ordinary"
        or "launch_recipe" not in launch
    ):
        raise CodegenError("Routed Q4_0 partials require an isolated ordinary launch.")
    (event,) = program["entry_events"]
    if event["kind"] != "tir.kernel_call" or event.get("barrier_before"):
        raise CodegenError("Routed Q4_0 phases require direct stream-ordered calls.")
    (call,) = calls
    parent = program["symbol"]
    yield {**program, "phased_parent": parent}, launch

    recipe = TaskLaunchRecipe(call["routed_reduce_elements"], call["routed_reduce_tile"], "ordinary")
    geometry = {"symbol": f"{parent}_reduce", "grid": list(recipe.grid_upper_bound)}
    yield (
        {**program, **geometry, "phased_parent": parent, "render_calls": [{**call, "routed_phase": "reduce"}]},
        {**launch, **geometry, "launch_recipe": recipe.to_data(), "compile_options": {"num_stages": 1}},
    )


def _expand_swiglu_phases(program, launch):
    calls = program["render_calls"]
    if not any(call.get("swiglu_split_k") for call in calls):
        yield program, launch
        return
    if (
        len(calls) != 1
        or len(program["entry_events"]) != 1
        or program["device_functions"]
        or program["pipeline_schedule"] is not None
        or launch["requires_grid_wide_sync"]
    ):
        raise CodegenError("Split-K SwiGLU requires an isolated, barrier-free call.")
    (call,) = calls
    plan = call["swiglu_split_k"]
    parent = program["symbol"]
    phases = (("partials", 2 * plan["tiles"] * plan["splits"]), ("finalize", plan["tiles"]))
    for phase, blocks in phases:
        symbol = parent if phase == "finalize" else f"{parent}_partials"
        geometry = {"symbol": symbol, "grid": [blocks, 1, 1]}
        phase_launch = {**launch, **geometry}
        if phase == "partials":
            phase_launch.pop("launch_recipe", None)
            phase_launch["enable_ubuf_saving"] = True
        yield (
            {**program, **geometry, "phased_parent": parent, "render_calls": [{**call, "swiglu_phase": phase}]},
            phase_launch,
        )
