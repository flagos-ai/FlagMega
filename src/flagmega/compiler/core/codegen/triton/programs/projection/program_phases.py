# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Program phases."""

import ast
import io
import re
import tokenize
from collections import Counter
from collections.abc import Mapping

from flagmega.abi.formats.q8_0.schedule import q8_k256_tile as q8_k256_tile
from flagmega.abi.programs.contracts import KERNEL_PROGRAM_DAG_SCHEMA as KERNEL_PROGRAM_DAG_SCHEMA
from flagmega.abi.programs.launch import target_kernel_programs as target_kernel_programs
from flagmega.compiler.core.codegen.triton.families.platforms.nvidia.sm120.projection_geometry import (
    int8_gemv_task_geometry as int8_gemv_task_geometry,
)
from flagmega.compiler.core.codegen.triton.families.platforms.nvidia.sm120.projection_geometry import (
    nvfp4_gemv_schedule as nvfp4_gemv_schedule,
)
from flagmega.compiler.core.codegen.triton.families.platforms.nvidia.sm120.projection_geometry import (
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
    from flagmega.compiler.core.codegen.triton.programs.projection.program_update_phases import (
        _expand_greedy_sample_phases,
        _expand_prefill_cache_update,
    )

    if any(_is_phased_greedy_sample(program) for program in programs):
        if streams is not None or "kernel_program_execution" not in module.metadata:
            raise CodegenError("Phased greedy argmax requires ordered structured program launches.")
        expanded = [
            phase for program, launch in zip(programs, launches, strict=True)
            for phase in _expand_greedy_sample_phases(program, launch)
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
    if any(call.get("variant") == "sm120_chunked_wy" and "native_phases" not in call for program in programs
           for call in program["render_calls"]):
        if streams is not None:
            raise CodegenError("SM120 chunked WY requires ordered program launches.")
        expanded = [
            phase for program, launch in zip(programs, launches, strict=True)
            for phase in _expand_sm120_wy(program, launch)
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
    elif call["family"] == "hyper_inject" and call["variant"] in ("portable", "local"):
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


_UNICODE_IDENT_RE = re.compile(r"[^\W\d]\w*")


def _collect_identifiers(value, out: set[str]) -> None:
    if isinstance(value, str):
        try:
            tree = ast.parse(value, mode="eval")
        except SyntaxError:
            try:
                out.update(
                    tok.string
                    for tok in tokenize.generate_tokens(io.StringIO(value).readline)
                    if tok.type == tokenize.NAME
                )
            except (tokenize.TokenError, IndentationError):
                out.update(_UNICODE_IDENT_RE.findall(value))
        else:
            out.update(node.id for node in ast.walk(tree) if isinstance(node, ast.Name))
    elif isinstance(value, Mapping):
        for item in value.values():
            _collect_identifiers(item, out)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _collect_identifiers(item, out)


def _prune_ascend_program(program) -> list[int] | None:
    if (
        program.get("entry_alias")
        or program.get("pipeline_schedule")
        or program.get("device_functions")
        or program.get("device_context_abi")
        or any("cold_stage_phase" in call for call in program.get("render_calls", ()))
    ):
        return None
    sig_args = list(program.get("signature_arguments", ()))
    if len(sig_args) <= 1:
        return None
    used: set[str] = set(program.get("scalar_arguments", ()))
    _collect_identifiers(program.get("entry_events", ()), used)
    _collect_identifiers(program.get("init_norm_sum_sq"), used)
    _collect_identifiers(program.get("ragged_state_advance"), used)
    keep = [i for i, name in enumerate(sig_args) if name in used]
    if not keep or len(keep) == len(sig_args):
        return None
    typed_args = list(program.get("typed_signature_arguments", sig_args))
    kept_names = [sig_args[i] for i in keep]
    kept_typed = [typed_args[i] for i in keep]
    kept_set = set(kept_names)
    program.update(
        signature_arguments=kept_names,
        typed_signature_arguments=kept_typed,
        signature=",\n    ".join(kept_typed),
        scalar_arguments=[n for n in program.get("scalar_arguments", ()) if n in kept_set],
        scoped_entry_arguments=[a for a in program.get("scoped_entry_arguments", ()) if a["name"] in kept_set],
    )
    if "unspecialized_pointer_arguments" in program:
        program["unspecialized_pointer_arguments"] = [
            n for n in program["unspecialized_pointer_arguments"] if n in kept_set
        ]
    return keep


def _prune_unused_ascend_arguments(projected):
    """Drop unused enclosing-function parameters from Ascend kernel entrypoints."""
    pruned = {
        program["symbol"]: keep
        for program in projected["programs"]
        if (keep := _prune_ascend_program(program)) is not None
    }
    if not pruned:
        return projected
    for launch in projected["kernels"]:
        keep = pruned.get(launch.get("entry_symbol"))
        if keep is None:
            continue
        old_bindings = launch["argument_bindings"]
        old_dynamic = set(launch.get("dynamic_argument_indices", ()))
        launch["argument_bindings"] = [old_bindings[i] for i in keep]
        launch["dynamic_argument_indices"] = [ni for ni, oi in enumerate(keep) if oi in old_dynamic]
    return projected
