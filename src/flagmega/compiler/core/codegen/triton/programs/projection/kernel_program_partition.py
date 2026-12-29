# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Kernel program partition."""

from collections.abc import Mapping

from flagmega.abi.formats.q8_0.schedule import q8_k256_tile as q8_k256_tile
from flagmega.abi.package.package_plan import plain_package_value
from flagmega.abi.programs.contracts import (
    KERNEL_PROGRAM_DAG_COMPLETION_SCHEMA,
    KERNEL_PROGRAM_MESH_DAG_SCHEMA,
    KERNEL_PROGRAM_MESH_SCHEMA,
    KERNEL_PROGRAM_SCHEMA,
)
from flagmega.abi.programs.contracts import KERNEL_PROGRAM_DAG_SCHEMA as KERNEL_PROGRAM_DAG_SCHEMA
from flagmega.abi.programs.launch import _valid_symbol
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
from flagmega.compiler.core.codegen.triton.programs.projection.kernel_launch_geometry import _task_owner_partition
from flagmega.compiler.core.codegen.triton.programs.projection.program_phases import _expand_phased_programs
from flagmega.compiler.core.codegen.triton.programs.synchronization import (
    corex_single_owner,
)
from flagmega.compiler.core.codegen.triton.programs.synchronization import (
    single_cta_barriers as _single_cta_barriers,
)
from flagmega.errors import CodegenError
from flagmega.ir.formats.block_formats import (
    iq4_schedule_supports_k as iq4_schedule_supports_k,
)
from flagmega.ir.formats.block_formats import (
    q5_v4_geometry_supports_k as q5_v4_geometry_supports_k,
)
from flagmega.ir.schemas.decode_geometry import is_exact_single_token
from flagmega.ir.schemas.launch_geometry import is_register_budget as is_register_budget


def _describe_program_partition(module, raw, descriptor, *, function_name=None, complete_scope=True):
    """Project an already verified partition in its actual function scope."""
    from flagmega.compiler.core.codegen.triton.programs.projection.kernel_launch_geometry import _entry_item_id
    from flagmega.compiler.core.codegen.triton.programs.projection.kernel_program_launch import (
        _build_program_launch,
        _emit_program_definition,
    )
    from flagmega.compiler.core.codegen.triton.programs.projection.program_phases import _tile_decode_elementwise

    function_name = module.entry if function_name is None else function_name
    from flagmega.abi.programs.dependencies import elide_completed_device_barriers, verify_program_dependencies
    from flagmega.ir.schemas.program_order import program_ancestors, program_stream_indices

    streams = program_stream_indices(
        raw, policy=module.metadata.get("kernel_program_stream_policy", "minimum_chains_v1")
    )
    external_writes = device_completion = accesses = None
    if streams is not None:
        external_writes, device_completion, accesses = verify_program_dependencies(
            module, raw, descriptor["runtime_binding"], with_accesses=True
        )
    if (
        not isinstance(raw, (tuple, list))
        or not raw
        or any(
            not isinstance(p, Mapping) or not isinstance(p.get("calls"), (tuple, list)) or not p["calls"] for p in raw
        )
    ):
        raise CodegenError("Kernel program cuts must be non-empty mappings with calls.")
    complete_entry = len(raw) == 1 and complete_scope
    events = descriptor["entry_events"]
    control_events = {"barrier", "drain", "handoff"}
    if any(
        e["kind"] not in control_events | {"tir.kernel_call", "pipeline_kernel_call", "function_call", "loop"}
        for e in events
    ):
        raise CodegenError("Kernel program cuts require complete executable entry regions.")
    if not complete_entry and any(e["kind"] == "handoff" for e in events):
        raise CodegenError("Kernel program cuts cannot cross a root handoff without an inter-program lifetime ABI.")
    root_calls = [_entry_item_id(e, function_name) for e in events if e["kind"] not in control_events]
    flat = [str(c) for request in raw for c in request["calls"]]
    if flat != root_calls or len(flat) != len(set(flat)):
        raise CodegenError(
            "Kernel program calls must exactly partition executable entry calls in their original order."
        )
    calls = {str(c["call"]): c for c in descriptor["render_calls"]}
    schedule = module.metadata.get("q8_schedule")
    vectorized = ()
    if schedule is not None:
        vectorized = tuple(schedule.get("vectorized_calls", ()))
        if (
            set(schedule) != {"requested", "resolved", "vectorized_calls"}
            or schedule["requested"] not in ("legacy", "vectorized")
            or schedule["resolved"] != ("vectorized" if vectorized else "legacy")
            or (vectorized and schedule["requested"] != "vectorized")
            or len(set(vectorized)) != len(vectorized)
        ):
            raise CodegenError("The requested and resolved Q8_0 schedules disagree.")
    buffer_plan = None
    if vectorized:
        from flagmega.ir import verify_buffer_plan

        if not is_exact_single_token(module):
            raise CodegenError("Vectorized Q8_0 requires batch-one decode.")
        buffer_plan = verify_buffer_plan(module)
    vectorized_set = set(vectorized)
    seen_vectorized = []
    definitions = {str(d["function"]): d for d in descriptor["device_functions"]}
    programs = []
    launches = []
    cursor = 0
    symbols = set()
    device_channels = {}
    for request in raw:
        symbol = request["symbol"]
        warps = request["num_warps"]
        if (
            not _valid_symbol(symbol)
            or symbol in symbols
            or type(warps) is not int
            or warps not in (1, 2, 4, 8, 16, 32)
        ):
            raise CodegenError("Kernel program symbols/num_warps are invalid.")
        symbols.add(symbol)
        grid = list(request.get("grid", descriptor["grid"]))
        corex_local = (
            request.get("program_kind") == "ordinary" and request.get("tasks_per_owner", 1) == 1
            and corex_single_owner(request.get("data_placement", {}), descriptor.get("platform"))
        )
        corex_single_cta = corex_local and grid == [1, 1, 1] and request["execution_mesh"]["kind"] == "fixed"
        segment, cursor, completion_elisions = _slice_program_events(
            request,
            events,
            cursor,
            control_events,
            programs,
            raw,
            streams,
            elide_completed_device_barriers,
            symbol,
            accesses,
            device_completion,
            grid,
        )
        selected, used_functions, visited_events, pipeline = _project_program_calls(
            calls,
            definitions,
            segment,
            vectorized_set,
            descriptor,
            buffer_plan,
            seen_vectorized,
            module,
            complete_entry,
        )
        mesh_context, task_owner, contiguous_gdn, attention_head_mesh = _resolve_task_owner_geometry(
            request, descriptor, pipeline, visited_events, module, selected, segment, function_name, corex_local
        )
        launch = _build_program_launch(
            streams,
            device_completion,
            symbol,
            segment,
            device_channels,
            visited_events,
            warps,
            selected,
            request,
            task_owner,
            descriptor,
            grid,
            external_writes,
            module,
            contiguous_gdn,
            corex_local,
            corex_single_cta,
        )
        launches.append(launch)
        _emit_program_definition(
            selected,
            used_functions,
            attention_head_mesh,
            descriptor,
            module,
            task_owner,
            contiguous_gdn,
            mesh_context,
            programs,
            symbol,
            warps,
            segment,
            request,
            pipeline,
            completion_elisions,
        )
    _verify_program_stream_channels(streams, program_ancestors, raw, device_channels, seen_vectorized, vectorized)
    programs, launches = _expand_phased_programs(
        programs, streams, module, launches, descriptor.get("target_architecture"),
    )
    if module.metadata.get("sm120_ordinary_decode"):
        tile_convolution = not module.metadata.get("untiled_gdn_convolution", False)
        tiled = [_tile_decode_elementwise(program, launch, tile_gdn_convolution=tile_convolution)
                 for program, launch in zip(programs, launches, strict=True)]
        programs, launches = (list(values) for values in zip(*tiled, strict=True))
    from flagmega.compiler.core.codegen.triton.programs.function_programs import (
        KERNEL_PROGRAM_FUNCTION_SCHEMA,
        project_function_programs,
    )

    has_mesh = any("execution_mesh" in p for p in raw)
    if has_mesh and not all("execution_mesh" in p for p in raw):
        raise CodegenError("Mesh program plans require complete mesh contracts.")
    expert_bank = module.metadata.get("expert_bank") is not None
    shared = (
        streams is not None
        and (not has_mesh or expert_bank)
        and project_function_programs(module, descriptor, programs, launches)
    )
    structured_bank = (
        expert_bank and module.metadata["expert_bank"].get("nvfp4") is not None
        and ("kernel_program_execution" in module.metadata or "tiered_banks" in module.metadata)
    )
    if expert_bank and not shared and not structured_bank:
        raise CodegenError("Expert bank programs require a verified function projection and dependency DAG.")
    if any(p.get("tasks_per_owner", 1) > 1 and p.get("scoped_entry_arguments") for p in programs):
        raise CodegenError("Task-to-owner programs cannot share writable CTA-private entry frames.")
    return {
        "kernel_program_schema": KERNEL_PROGRAM_MESH_DAG_SCHEMA
        if has_mesh and streams is not None
        else KERNEL_PROGRAM_MESH_SCHEMA
        if has_mesh
        else KERNEL_PROGRAM_FUNCTION_SCHEMA
        if shared
        else KERNEL_PROGRAM_DAG_COMPLETION_SCHEMA
        if streams is not None
        else KERNEL_PROGRAM_SCHEMA,
        "kernels": launches,
        "programs": programs,
        **({"q8_schedule": plain_package_value(schedule)} if schedule is not None else {}),
    }


def _verify_program_stream_channels(streams, program_ancestors, raw, device_channels, seen_vectorized, vectorized):
    if streams is not None:
        ancestors = program_ancestors(raw)
        for index, request in enumerate(raw):
            if device_channels[request["symbol"]] and any(
                device_channels[previous["symbol"]] and previous["symbol"] not in ancestors[request["symbol"]]
                for previous in raw[:index]
            ):
                raise CodegenError("Unordered device rendezvous require distinct distributed synchronization channels.")
    if tuple(seen_vectorized) != vectorized:
        raise CodegenError("Vectorized Q8_0 schedule differs from its ordered launch bindings.")

def _slice_program_events(
    request,
    events,
    cursor,
    control_events,
    programs,
    raw,
    streams,
    elide_completed_device_barriers,
    symbol,
    accesses,
    device_completion,
    grid,
):
    from flagmega.compiler.core.codegen.triton.programs.projection.kernel_launch_geometry import _incoming_completion

    segment = []
    remaining = len(request["calls"])
    while remaining:
        event = events[cursor]
        cursor += 1
        segment.append(event)
        remaining -= event["kind"] not in control_events
    # Drains use the preceding call's pipe instances. Keep them with
    # that call so their endpoint pointers never escape its kernel.
    while cursor < len(events) and events[cursor]["kind"] == "drain":
        segment.append(events[cursor])
        cursor += 1
    if len(programs) == len(raw) - 1:
        segment.extend(events[cursor:])
        cursor = len(events)
    segment = _incoming_completion(segment)
    completion_elisions = []
    if streams is not None:
        segment, completion_elisions = elide_completed_device_barriers(
            segment, symbol, raw, accesses, device_completion
        )
        segment = _incoming_completion(segment)
    if (
        grid == [1, 1, 1]
        and request.get("program_kind") == "ordinary"
        and "launch_recipe" not in request
        and request.get("tasks_per_owner", 1) == 1
    ):
        segment = _single_cta_barriers(segment)
    return segment, cursor, completion_elisions


def _project_program_calls(
    calls, definitions, segment, vectorized_set, descriptor, buffer_plan, seen_vectorized, module, complete_entry
):
    from flagmega.compiler.core.codegen.triton.programs.projection.kernel_launch_geometry import _events
    from flagmega.compiler.core.codegen.triton.programs.projection.structured_epilogues import _verify_q8_k256_views

    selected = {}
    used_functions = {}
    visited_events = []

    def visit(local_events, *, selected=selected, used_functions=used_functions, visited_events=visited_events):
        for event in _events(local_events):
            visited_events.append(event)
            if event["kind"] in {"tir.kernel_call", "pipeline_kernel_call"}:
                selected[event["call"]] = calls[event["call"]]
            elif event["kind"] == "function_call":
                name = str(event["callee"])
                if name in used_functions:
                    continue
                definition = definitions[name]
                used_functions[name] = definition
                schedule = definition["schedule"]
                visit(schedule["consumer_events"])

    visit(segment)
    for call_id in selected.keys() & vectorized_set:
        call = selected[call_id]
        _verify_q8_k256_views(call, descriptor, buffer_plan)
        selected[call_id] = {**call, "q8_schedule": "vectorized"}
        seen_vectorized.append(call_id)
    from flagmega.compiler.core.codegen.triton.programs.pipeline_programs import project_pipeline_schedule

    pipeline = project_pipeline_schedule(
        module, descriptor["pipeline_schedule"], segment, complete_entry=complete_entry
    )
    return selected, used_functions, visited_events, pipeline


def _resolve_task_owner_geometry(
    request, descriptor, pipeline, visited_events, module, selected, segment, function_name, corex_local
):

    from flagmega.compiler.core.codegen.triton.programs.projection.vector_core_partitions import (
        _ascend_sibling_partition,
    )

    mesh_context = {}
    if corex_local or ("execution_mesh" in request and descriptor.get("platform") == "ascend"):
        from flagmega.compiler.core.codegen.triton.tir_package import _local_mesh

        mesh_context = _local_mesh(request["data_placement"])
        if (
            any(extent != 1 for extent in mesh_context["mesh_hierarchy"])
            or request.get("requires_grid_wide_sync")
            or pipeline is not None
        ):
            raise CodegenError(
                f"Local Triton program {request['symbol']!r} requires a single data owner "
                "and no transfer pipeline or grid wait."
            )
        mesh_context.update(
            distributed_entry=False,
            use_tle=False,
            grid_barrier_axis_groups=(),
            dynamic_execution=request["execution_mesh"]["kind"] == "dynamic",
            single_owner_cta_tasks=request.get("tasks_per_owner", 1) > 1,
        )
    elif "execution_mesh" in request:
        from flagmega.compiler.core.codegen.triton.tir_package import _attach_grid_barrier_axis_groups, _mesh_context

        mesh_context = _mesh_context(request["data_placement"])
        mesh_context.update(
            distributed_entry=True, use_tle=True, dynamic_execution=request["execution_mesh"]["kind"] == "dynamic"
        )
        # Scope the rendezvous to the events reached by this program.
        mesh_context["grid_barrier_axis_groups"] = _attach_grid_barrier_axis_groups(
            visited_events, None, mesh_context
        )
    task_descriptor = {**descriptor, **mesh_context}
    if (
        descriptor.get("platform") == "ascend"
        and request.get("tasks_per_owner", 1) > 1
        and len(request["calls"]) > 1
    ):
        task_owner = _ascend_sibling_partition(module, request, task_descriptor, selected, segment, function_name)
    else:
        task_owner = _task_owner_partition(
            request,
            task_descriptor,
            list(selected.values()),
            events=segment,
            target_capability=module.metadata.get("target_capability"),
        )
    contiguous_gdn = next(
        (
            call
            for call in selected.values()
            if (call.get("family"), call.get("variant")) == ("gdn_recurrent", "contiguous")
        ),
        None,
    )
    if contiguous_gdn:
        if not task_owner or task_owner["tasks_per_owner"] <= 1:
            raise CodegenError("Contiguous GDN requires independent Ascend head tasks.")
        mesh_context["use_tle"] = contiguous_gdn["value_tile"] < contiguous_gdn["head_value_block"]
    attention_head_mesh = bool(task_owner and "attention_writers" in task_owner)
    if attention_head_mesh:
        # The event verifier proved this call follows the full-grid
        # barrier. Only the combine invocation is predicated.
        segment[-1]["participation_active"] = "_flagmega_task_index == 0"
    return mesh_context, task_owner, contiguous_gdn, attention_head_mesh
