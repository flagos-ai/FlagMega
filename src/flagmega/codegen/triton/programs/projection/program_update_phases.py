# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Program update phases."""

import re

from flagmega.abi.formats.q8_0.schedule import q8_k256_tile as q8_k256_tile
from flagmega.abi.programs.contracts import KERNEL_PROGRAM_DAG_SCHEMA as KERNEL_PROGRAM_DAG_SCHEMA
from flagmega.abi.programs.contracts import (
    vector_core_launch_options as ascend_launch_options,
)
from flagmega.abi.programs.launch import target_kernel_programs as target_kernel_programs
from flagmega.codegen.triton.families.platforms.nvidia.sm120.projection_geometry import (
    int8_gemv_task_geometry as int8_gemv_task_geometry,
)
from flagmega.codegen.triton.families.platforms.nvidia.sm120.projection_geometry import (
    nvfp4_gemv_schedule as nvfp4_gemv_schedule,
)
from flagmega.codegen.triton.families.platforms.nvidia.sm120.projection_geometry import (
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


def _expand_ascend_vocab_phases(program, launch):
    calls = program["render_calls"]
    if not any(call.get("ascend_split_k_vocab") for call in calls):
        yield program, launch
        return
    if (
        len(calls) != 1
        or len(program["entry_events"]) != 1
        or program["device_functions"]
        or program["pipeline_schedule"] is not None
        or launch["requires_grid_wide_sync"]
    ):
        raise CodegenError("Split-K Ascend GEMV requires an isolated, barrier-free call.")
    (call,) = calls
    plan = call["ascend_split_k_vocab"]
    parent = program["symbol"]
    phases = ([("prepare", 1)] if plan.get("prepare", True) else []) + [("gemv", plan["cores"])]
    if plan["tail"]:
        phases.append(("reduce", plan["tail"]))
    for phase, blocks in phases:
        symbol = parent if phase == "gemv" else f"{parent}_{phase}"
        geometry = {"symbol": symbol, "grid": [blocks, 1, 1]}
        phase_launch = {**launch, **geometry}
        partition = phase_launch.pop("task_owner_partition")
        phase_call = {**call, "ascend_vocab_phase": phase}
        if phase == "gemv":
            # The workspace and K partition use the selected static launch grid.
            phase_launch["task_owner_partition"] = {
                key: value for key, value in partition.items() if key != "persistent_ascend"
            }
        else:
            phase_launch["compile_options"] = {"num_stages": 1}
            phase_call["parameters"] = {**call["parameters"], "ascend_num_stages": 1}
        yield (
            {**program, **geometry, "phased_parent": parent, "render_calls": [phase_call]},
            phase_launch,
        )


def _expand_greedy_sample_phases(program, launch):
    from flagmega.codegen.triton.programs.projection.kernel_launch_geometry import greedy_sample_chunk
    from flagmega.codegen.triton.programs.projection.program_phases import _is_phased_greedy_sample

    if not _is_phased_greedy_sample(program):
        yield program, launch
        return
    if (
        len(program["entry_events"]) != 1
        or program["device_functions"]
        or program["pipeline_schedule"] is not None
        or launch["requires_grid_wide_sync"]
        or "launch_recipe" in launch
    ):
        raise CodegenError("Phased greedy argmax requires an isolated, barrier-free call.")
    (event,) = program["entry_events"]
    if event["kind"] != "tir.kernel_call" or event.get("barrier_before"):
        raise CodegenError("Phased greedy argmax requires a direct call with stream-ordered phases.")
    (call,) = program["render_calls"]
    parent = program["symbol"]
    owner_ctas = program["tasks_per_owner"]
    capacity = call["local_capacity"]
    call = {**call, "partial_owner_count": owner_ctas}
    if "ascend_greedy_cores" in call["parameters"]:
        waves = -(-capacity // (call["tile"] * owner_ctas))
        partials = {**call, "greedy_phase": "partials", "greedy_waves": waves}
        call["greedy_phase"] = "finalize"
    else:
        chunk = greedy_sample_chunk(capacity, call["tile"], owner_ctas)
        vocab_index = f"(_flagmega_task_index * {chunk} + vocab_offsets)"
        partials = {**call, "local_capacity": chunk, "partial_owner_index": "_flagmega_task_index"}
        for field in ("active", "logits_offset", "logical_index"):
            partials[field] = re.sub(r"\bvocab_offsets\b", vocab_index, call[field])
        partials["active"] = f"({partials['active']}) & ({vocab_index} < {capacity})"
    partial_geometry = {"symbol": f"{parent}_partials", "grid": [owner_ctas, 1, 1], "num_warps": 4}
    yield (
        {
            **program,
            **partial_geometry,
            "phased_parent": parent,
            "single_owner_cta_tasks": True,
            "mesh_context": {**program.get("mesh_context", {}), "single_owner_cta_tasks": True},
            "render_calls": [partials],
            "entry_events": [{**event, "symbol": f"{event['symbol']}__partials"}],
        },
        {**launch, **partial_geometry},
    )
    finalize_geometry = {"grid": [1, 1, 1], "num_warps": 1}
    finalize_launch = {**launch, **finalize_geometry}
    finalize_launch.pop("task_owner_partition")
    yield (
        {
            **program,
            **finalize_geometry,
            "tasks_per_owner": 1,
            "phased_parent": parent,
            "render_calls": [call],
            "entry_events": [{**event, "symbol": f"{event['symbol']}__finalize"}],
        },
        finalize_launch,
    )


def _expand_prefill_cache_update(program, launch):
    calls = program["render_calls"]
    if not any(call.get("prefill_cache_update") for call in calls):
        yield program, launch
        return
    if (len(calls) != 1 or len(program["entry_events"]) != 1 or program["device_functions"]
            or program["pipeline_schedule"] is not None or launch["requires_grid_wide_sync"]
            or "launch_recipe" not in launch):
        raise CodegenError("SM120 prefill cache update requires one isolated task launch.")
    (call,) = calls
    parent = program["symbol"]
    metadata = {"symbol": f"{parent}_metadata", "grid": [1, 1, 1]}
    metadata_launch = {**launch, **metadata}
    del metadata_launch["launch_recipe"]
    yield (
        {**program, **metadata, "phased_parent": parent, "render_calls": [{**call, "cache_metadata_phase": True}]},
        metadata_launch,
    )
    yield program, launch
    if call.get("pooled_ratio") and not call.get("transactional_verify"):
        tail = {"symbol": f"{parent}_tail", "grid": [1, 1, 1]}
        tail_launch = {**launch, **tail}
        del tail_launch["launch_recipe"]
        yield (
            {**program, **tail, "phased_parent": parent, "render_calls": [{**call, "cache_tail_phase": True}]},
            tail_launch,
        )


def _expand_qsa_phases(program, launch):
    calls = program["render_calls"]
    if any(call.get("pooled_prefill") or call.get("pooled_decode") for call in calls):
        from flagmega.codegen.triton.renderers.attention.phased_qsa import expand_pooled_qsa_phases

        yield from expand_pooled_qsa_phases(program, launch)
        return
    if not any(call.get("phased_qsa") for call in calls):
        yield program, launch
        return
    if (
        len(calls) != 1
        or program["pipeline_schedule"] is not None
        or launch["requires_grid_wide_sync"]
        or launch["grid"] != [1, 1, 1]
        or launch.get("program_kind") != "ordinary"
    ):
        raise CodegenError("Phased QSA requires one isolated ordinary owner.")
    (call,) = calls
    parent = program["symbol"]
    phases = [("merge", 1)]
    if call["can_rank"]:
        phases.insert(0, ("score", call["score_tasks"]))
        if call.get("ascend_ordered_qsa"):
            phases.append(("order", 1))
    for i, (phase, tasks) in enumerate(phases):
        geometry = {"symbol": parent if i == len(phases) - 1 else f"{parent}_{phase}", "grid": [tasks, 1, 1]}
        yield (
            {**program, **geometry, "phased_parent": parent, "render_calls": [{**call, "qsa_phase": phase}]},
            {**launch, **geometry},
        )


def _expand_whole_head_phases(program, launch):
    if not any(call.get("phased_whole_head") for call in program["render_calls"]):
        yield program, launch
        return
    if (
        len(program["render_calls"]) != 1
        or len(program["entry_events"]) != 1
        or program["device_functions"]
        or program["pipeline_schedule"] is not None
        or launch["requires_grid_wide_sync"]
        or "launch_recipe" in launch
    ):
        raise CodegenError("Phased whole-head GDN requires an isolated, barrier-free call.")
    (call,) = program["render_calls"]
    parent = program["symbol"]
    for phase, tasks, warps in call["phase_launches"]:
        symbol = parent if phase == "core" else f"{parent}_{phase}"
        geometry = dict(symbol=symbol, grid=[tasks, 1, 1], num_warps=warps)
        phase_program = {
            **program,
            **geometry,
            "tasks_per_owner": tasks,
            "phased_parent": parent,
            "render_calls": [{**call, "whole_head_phase": phase}],
        }
        if phase == "core" and "whole_head_core_operands" in call:
            event, = program["entry_events"]
            core = {**event["whole_head_core_operands"], "grid": tasks, "warps": warps,
                    "load_modifier": call["state_load_modifier"], "store_modifier": call["state_store_modifier"],
                    "grouped_value_heads": call["grouped_value_heads"],
                    **{key: call[key] for key in ("key_heads", "value_heads", "key_dim", "value_dim")}}
            phase_program["entry_events"] = [{**event, "whole_head_core": core}]
        phase_options = ascend_launch_options(call.get("phase_options", {}).get(phase, {}))
        phase_launch = {**launch, **geometry, **phase_options}
        if phase != "core":
            phase_program.pop("maxnreg", None)
            phase_launch.pop("maxnreg", None)
            phase_launch.pop("task_owner_partition", None)
        cap = call.get("phase_maxnreg", {}).get(phase)
        if cap is not None:
            phase_program["maxnreg"] = phase_launch["maxnreg"] = cap
        yield phase_program, phase_launch


def _expand_gdn_recurrent_phases(program, launch):
    calls = program["render_calls"]
    if not any(call.get("gdn_split_v") for call in calls):
        yield program, launch
        return
    if (
        len(calls) != 1
        or len(program["entry_events"]) != 1
        or program["device_functions"]
        or program["pipeline_schedule"] is not None
        or launch["requires_grid_wide_sync"]
        or "launch_recipe" in launch
    ):
        raise CodegenError("Split-V GDN requires one isolated, barrier-free recurrent call.")
    (call,) = calls
    (event,) = program["entry_events"]
    partition = launch.get("task_owner_partition")
    heads = call["value_heads"]
    if (
        event["kind"] != "tir.kernel_call"
        or event.get("barrier_before")
        or partition is None
        or partition["tasks_per_owner"] != heads
    ):
        raise CodegenError("Split-V GDN requires independent, complete heads in one data owner.")
    parent = program["symbol"]
    phases = [("update", call["gdn_vector_cores"]), ("finish", heads)]
    if call["gdn_prepare_heads"]:
        phases.insert(0, ("prepare", heads))
    for phase, tasks in phases:
        symbol = parent if phase == "update" else f"{parent}_{phase}"
        geometry = {"symbol": symbol, "grid": [tasks, 1, 1]}
        yield (
            {
                **program,
                **geometry,
                "phased_parent": parent,
                "tasks_per_owner": tasks,
                "render_calls": [{**call, "gdn_phase": phase}],
            },
            {**launch, **geometry, "task_owner_partition": {**partition, "tasks_per_owner": tasks}},
        )
