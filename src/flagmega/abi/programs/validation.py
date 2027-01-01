# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Validation."""

from collections.abc import Mapping

from flagmega.abi.native.config import CppCodegenConfig
from flagmega.abi.package.call_abi import dynamic_grid_expressions
from flagmega.abi.package.package_plan import plain_package_value, verify_program_mesh
from flagmega.abi.package.provider import launch_policy, layout_flag, persistent_vector_core_partition, phase_role
from flagmega.abi.programs.contracts import (
    KERNEL_PROGRAM_DAG_COMPLETION_SCHEMA,
    KERNEL_PROGRAM_DAG_SCHEMA,
    KERNEL_PROGRAM_FUNCTION_SCHEMA,
    KERNEL_PROGRAM_MESH_DAG_SCHEMA,
    KERNEL_PROGRAM_MESH_SCHEMA,
    KERNEL_PROGRAM_SCHEMA,
    KERNEL_PROGRAM_STRUCTURED_SCHEMA,
    VECTOR_CORE_PROGRAM_OPTIONS,
    is_bounded_pdl_bucket,
    is_static_pdl_eligible,
    is_static_pdl_schedule,
    pdl_ordered_entries,
    vector_core_launch_options,
    vector_core_program_options,
)
from flagmega.abi.programs.dependencies import verify_program_dependencies
from flagmega.abi.programs.shared_expert import shared_expert_launch_options
from flagmega.errors import ArtifactError, CodegenError
from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe
from flagmega.ir.schemas.program_execution import CallInvocation, LoopInvocation, verify_program_execution
from flagmega.ir.schemas.program_order import program_stream_indices
from flagmega.ir.tir.kernels.kernel_dispatch import kernel_dispatch_for_call


def _verify_cpp_root_threads(codegen, abi):
    config = CppCodegenConfig.from_data(codegen["cpp_codegen_config"]) if "cpp_codegen_config" in codegen else None
    planned = abi.package_plan["launch"]["num_warps"]
    warp_size = abi.capability_snapshot.get("warp_size", codegen.get("warp_size"))
    policy = launch_policy(abi.target_platform)
    expected = (config.block_threads if config and config.block_threads is not None
                else policy.threads(planned, warp_size))
    if type(codegen.get("block_threads")) is not int or codegen["block_threads"] != expected:
        raise ArtifactError("Executable block_threads differs from the typed TIR package plan.")


def verify_structured_schedule(module, execution, launches, *, message):
    plan = verify_program_execution(module)
    if plan is None:
        raise ArtifactError(message)
    typed = plain_package_value(module.metadata["kernel_program_execution"])
    actual = plain_package_value(execution)
    _verify_invocation_paths(plan, launches, message)
    if actual == typed:
        return
    if not isinstance(actual, Mapping) or actual.keys() != typed.keys():
        raise ArtifactError(message)
    if any(actual[key] != value for key, value in typed.items() if key != "functions"):
        raise ArtifactError(message)
    if not isinstance(actual["functions"], list) or len(actual["functions"]) != len(typed["functions"]):
        raise ArtifactError(message)

    requests = {request["symbol"]: request for request in module.metadata["kernel_program_partition"]}
    for original, projected in zip(typed["functions"], actual["functions"], strict=True):
        if not isinstance(projected, Mapping) or projected.keys() != original.keys() or any(
                projected[key] != value for key, value in original.items() if key != "steps"):
            raise ArtifactError(message)
        kept = iter(projected["steps"])
        following = next(kept, None)
        previous = None
        for step in original["steps"]:
            if step == following:
                previous = step
                following = next(kept, None)
                continue
            # HC epilogue folding may publish two typed calls through one
            # backend entry. Only adjacent program steps can collapse.
            if step["kind"] != "program" or previous is None or previous["kind"] != "program":
                raise ArtifactError(message)
            before, after = (tuple(requests[item["symbol"]]["calls"]) for item in (previous, step))
            if not any(tuple(launch["calls"]) == (*before, *after) for launch in launches):
                raise ArtifactError(message)
            previous = None
        if following is not None:
            raise ArtifactError(message)


def _verify_invocation_paths(plan, launches, message):
    """Resolve the published call path using typed For bounds and call edges."""
    functions = {function.function: function.steps for function in plan.functions}
    transfers = {
        "initial": ("initial", "current"), "result": ("current", "result"),
        "stage": ("yielded", "staging"), "commit": ("staging", "current"),
    }

    def scope(path, *, stop_at_loop=False):
        name = plan.entry
        cursor = iter(path)
        for call in cursor:
            step = next((step for step in functions[name]
                         if isinstance(step, (CallInvocation, LoopInvocation)) and step.call == call), None)
            if step is None:
                raise ArtifactError(message)
            if isinstance(step, LoopInvocation):
                iteration = next(cursor, None)
                if stop_at_loop and iteration is None:
                    return step
                try:
                    index = int(iteration)
                except (TypeError, ValueError) as error:
                    raise ArtifactError(message) from error
                if str(index) != iteration or index not in range(step.start, step.stop, step.step):
                    raise ArtifactError(message)
                if stop_at_loop and path[-2:] == (call, iteration):
                    return step
            name = step.callee
        if stop_at_loop:
            raise ArtifactError(message)
        return name

    for launch in launches:
        path = launch.get("call_path")
        if not isinstance(path, (list, tuple)) or any(not isinstance(key, str) for key in path):
            raise ArtifactError(message)
        path = tuple(path)
        kind = launch.get("invocation_kind", "program")
        if kind == "program":
            scope(path)
        elif kind == "loop_copy":
            if (not path or path[-1] not in transfers or
                    tuple(launch.get("transfer", ())) != transfers[path[-1]]):
                raise ArtifactError(message)
            scope(path[:-1], stop_at_loop=True)
        elif kind != "device_completion" or launch.get("calls") or launch.get("requires_grid_wide_sync") is not True:
            raise ArtifactError(message)


def verify_runtime_binding(binding, typed, *, message="Runtime binding differs from the typed physical call ABI."):
    if not isinstance(binding, Mapping):
        raise ArtifactError(message)
    # The source expands device context and counters outside the root pools.
    expected = plain_package_value(typed)
    expected["signature"] = [name for name in expected["signature"]
                             if name not in {"device_dptr", "_flagmega_counters"}]
    actual = plain_package_value(binding)
    # Derived source roots are source/runtime aliases declared separately
    # from the physical byte-pool allocation ABI. Their exact table is checked
    # by _verify_root_signature after this physical binding comparison.
    if isinstance(actual, dict):
        actual.pop("source_root_views", None)
    if actual != expected:
        raise ArtifactError(message)


_MESH_SCHEMAS = {KERNEL_PROGRAM_MESH_SCHEMA, "flagmega.kernel-programs/v6-mesh", KERNEL_PROGRAM_MESH_DAG_SCHEMA}
_STRUCTURED_SCHEMAS = {KERNEL_PROGRAM_STRUCTURED_SCHEMA, "flagmega.kernel-programs/v5-structured"}
_PARTITION_SCHEMAS = _MESH_SCHEMAS | {
    KERNEL_PROGRAM_SCHEMA, KERNEL_PROGRAM_DAG_SCHEMA, KERNEL_PROGRAM_DAG_COMPLETION_SCHEMA,
    KERNEL_PROGRAM_FUNCTION_SCHEMA,
}


def verify_triton_programs(codegen, module, abi, *, allow_launch_options=True):
    """Verify launch resources without importing or executing generated Python."""
    from flagmega.abi.programs.checks.structured_validation import _verify_structured_programs

    schema = codegen.get("kernel_program_schema")
    raw = codegen.get("kernels")
    requests = module.metadata.get("kernel_program_partition")
    if requests is None:
        if raw or schema is not None or codegen.get("program_execution") is not None:
            raise ArtifactError("Kernel programs have no typed TIR partition.")
        return ()
    if not isinstance(raw, (tuple, list)) or not raw or any(not isinstance(spec, Mapping) for spec in raw):
        raise ArtifactError("Kernel program entries differ from the typed TIR partition.")
    if plain_package_value(abi.package_plan.get("programs")) != plain_package_value(requests):
        raise ArtifactError("Kernel program partition differs from the typed package plan.")
    if schema in _STRUCTURED_SCHEMAS:
        return _verify_structured_programs(codegen, module, abi, raw, requests)
    if schema not in _PARTITION_SCHEMAS or len(raw) != len(requests) or codegen.get("program_execution") is not None:
        raise ArtifactError("Kernel program resource schema differs from its typed TIR partition.")
    return _verify_flat_programs(codegen, module, abi, raw, requests, schema, allow_launch_options)


def _verify_flat_programs(codegen, module, abi, raw, requests, schema, allow_launch_options):
    mesh_programs = schema in _MESH_SCHEMAS
    mesh_dag = schema == KERNEL_PROGRAM_MESH_DAG_SCHEMA
    shared = schema == KERNEL_PROGRAM_FUNCTION_SCHEMA or mesh_dag and module.metadata.get("expert_bank") is not None
    completion = shared or mesh_dag or schema == KERNEL_PROGRAM_DAG_COMPLETION_SCHEMA
    dag = completion or schema == KERNEL_PROGRAM_DAG_SCHEMA
    streams = program_stream_indices(requests, policy=module.metadata.get(
        "kernel_program_stream_policy", "minimum_chains_v1"))
    if dag != (streams is not None):
        raise ArtifactError("Kernel program dependency schema differs from its TIR request.")
    if dag:
        external_writes, device_completion = verify_program_dependencies(
            module, requests, codegen["runtime_binding"], with_device_completion=True)
    selected = _selected_parameters(module)
    static_pdl = (
        layout_flag(module.metadata, "bounded_programmatic_launch")
        and not is_bounded_pdl_bucket(module.metadata)
    )
    pdl_entries = _verify_static_pdl(module, abi, raw, codegen["runtime_binding"]) if static_pdl else set()
    result = []
    for spec, request in zip(raw, requests, strict=True):
        if (spec.get("entry_symbol") or spec["symbol"]) in pdl_entries:
            request = {**request, "launch_pdl": True}
        grid_fields = _verify_dynamic_grid(spec, request)
        options = _program_options(spec, request, selected, abi.target_platform, allow_launch_options)
        if mesh_programs:
            verify_program_mesh(module, request)
        _verify_task_owner(spec, request, abi)
        if (
            not isinstance(spec, Mapping)
            or set(spec)
            != ({"symbol", "grid", "num_warps", "dynamic_argument_indices", "requires_grid_wide_sync", "calls"}
                | ({"depends_on", "stream_index", "external_writes"} if dag else set())
                | ({"device_completion"} if completion else set())
                | ({"entry_function", "entry_symbol", "argument_bindings"} if shared else set())
                | ({"task_owner_partition"} if request.get("tasks_per_owner", 1) > 1 else set())
                | ({'execution_mesh', 'program_kind', 'data_placement'} if mesh_programs else set())
                | ({'launch_recipe'} if mesh_programs and 'launch_recipe' in request else set())
                | ({'maxnreg'} if 'maxnreg' in request else set())
                | grid_fields | options)
            or spec.get("symbol") != request.get("symbol")
            or spec.get("num_warps") != request.get("num_warps")
            or spec.get('maxnreg') != request.get('maxnreg')
            or any(plain_package_value(spec.get(key)) != plain_package_value(request.get(key))
                   for key in ('execution_mesh', 'program_kind', 'data_placement', 'launch_recipe')
                   if mesh_programs)
            or plain_package_value(spec.get("calls")) != plain_package_value(request.get("calls"))
        ):
            raise ArtifactError("Kernel program resources differ from the typed TIR request.")
        if dag and (
            plain_package_value(spec.get("depends_on")) != plain_package_value(request["depends_on"])
            or type(spec.get("stream_index")) is not int
            or spec["stream_index"] != streams[spec["symbol"]]
            or not isinstance(spec.get("external_writes"), (tuple, list))
            or any(type(v) is not int or v < 0 or v >= len(codegen["runtime_binding"]["arguments"])
                   for v in spec["external_writes"])
            or tuple(spec["external_writes"]) != external_writes[spec["symbol"]]
        ):
            raise ArtifactError("Kernel program dependencies differ from the typed program plan.")
        if completion and (type(spec.get("device_completion")) is not bool
                           or spec["device_completion"] != device_completion[spec["symbol"]]
                           or spec["device_completion"] and spec["requires_grid_wide_sync"] is not True):
            raise ArtifactError("Kernel program device completion differs from its typed peer effects.")
        if ("requires_grid_wide_sync" in request
                and spec.get("requires_grid_wide_sync") is not request["requires_grid_wide_sync"]):
            raise ArtifactError("Program synchronization differs from the typed TIR request.")
        warps = spec["num_warps"]
        grid = spec["grid"]
        dynamic = spec["dynamic_argument_indices"]
        if (
            type(warps) is not int
            or warps not in (1, 2, 4, 8, 16, 32)
            or not isinstance(grid, (tuple, list))
            or len(grid) != 3
            or any(type(v) is not int or v <= 0 for v in grid)
            or not isinstance(dynamic, (tuple, list))
            or any(type(v) is not int or v < 0 for v in dynamic)
            or tuple(dynamic) != _expected_dynamic(spec, codegen)
            or type(spec["requires_grid_wide_sync"]) is not bool
        ):
            raise ArtifactError("Invalid kernel program physical launch resources.")
        result.append({**spec, "grid": tuple(grid), "dynamic_argument_indices": tuple(dynamic)})
    return tuple(result)



def _verify_dynamic_grid(spec, request):
    raw_recipe = request.get("launch_recipe")
    expected = dynamic_grid_expressions(TaskLaunchRecipe.from_data(raw_recipe)) if raw_recipe else None
    if plain_package_value(spec.get("dynamic_grid_expressions")) != expected:
        raise ArtifactError("Kernel program dynamic grid differs from the typed task recipe.")
    if expected is None:
        return set()
    if (plain_package_value(spec.get("launch_recipe")) != plain_package_value(raw_recipe)
            or tuple(spec["grid"]) != TaskLaunchRecipe.from_data(raw_recipe).grid_upper_bound
            or spec.get("requires_grid_wide_sync")):
        raise ArtifactError("Symbolic task recipe requires a verified upper grid and an independent launch.")
    return {"dynamic_grid_expressions"}


def _selected_parameters(module):
    return {node.id: dispatch.microkernel.parameters for node in module.nodes
            if (dispatch := kernel_dispatch_for_call(module, node)) is not None and dispatch.microkernel is not None}


def _program_options(spec, request, selected, platform, allowed, *, structured=False):
    expected = {key: request[key] for key in ("launch_pdl", "enable_static_shared") if key in request}
    if any(type(value) is not bool for value in expected.values()):
        raise ArtifactError("Invalid typed program launch options.")
    if expected.get("launch_pdl") and spec.get("requires_grid_wide_sync"):
        raise ArtifactError("PDL is incompatible with program grid synchronization.")
    if not structured:
        calls = [{"parameters": selected[call]} for call in request["calls"] if call in selected]
        expected.update(vector_core_program_options(platform, calls))
    actual = vector_core_launch_options(spec, error_type=ArtifactError)
    actual.update({key: spec[key] for key in ("launch_pdl", "enable_static_shared") if key in spec})
    if structured:
        # Structured lowering can add per-phase vector-core selections.
        actual = {key: value for key, value in actual.items() if key not in VECTOR_CORE_PROGRAM_OPTIONS}
    if (actual and not allowed or actual.keys() != expected.keys()
            or any(type(actual[key]) is not type(value) or actual[key] != value for key, value in expected.items())):
        raise ArtifactError("Program options/resources differ from the rebuilt typed package.")
    extras = set(expected)
    if "compile_options" in spec:
        if not isinstance(spec["compile_options"], Mapping):
            raise ArtifactError("Invalid program compile options.")
        extras.add("compile_options")
    prefill_stages = {
        _prefill_stage_count(spec["entry_symbol"], request["symbol"], params)
        for call in request["calls"] if phase_role(params := selected.get(call, {}))
        in ("chunked_wy", "token_scan", "paged_flash") and "num_stages" in params
    }
    if prefill_stages:
        (stages,) = prefill_stages
        if spec.get("compile_options") != {"num_stages": stages}:
            raise ArtifactError("Prefill pipeline stage count differs from the selected variant.")
    return extras


def _prefill_stage_count(symbol, parent, params):
    if phase_role(params) != "paged_flash":
        return params["num_stages"]
    if params.get("prefill_quad_cap") == 1024 and symbol == f"{parent}_prefill_query":
        return 1
    if params.get("prefill_pair_start") and symbol in (parent, f"{parent}_union_pair", f"{parent}_core_pair"):
        return 1
    if symbol in (parent, f"{parent}_prefill_query"):
        return params.get("sparse_num_stages", params["num_stages"])
    return params["num_stages"]


def _verify_task_owner(spec, request, abi, *, grid_override=None, check_grid=True):
    tasks = request.get("tasks_per_owner", 1)
    partition = spec.get("task_owner_partition")
    grid = (list(request.get("grid", abi.package_plan["launch"]["grid"]))
            if grid_override is None else grid_override)
    fields = launch_policy(abi.target_platform).vector_core
    if tasks > 1:
        if not isinstance(partition, Mapping) or type(partition.get("tasks_per_owner")) is not int:
            raise ArtifactError("Missing typed program task ownership.")
        if partition["tasks_per_owner"] != tasks:
            raise ArtifactError("Kernel program task ownership differs from its typed callee write partition.")
        persistent = persistent_vector_core_partition(partition)
        if persistent:
            cores = abi.capability_snapshot.get("vector_core_num")
            if fields is None or type(cores) is not int or cores < 1:
                raise ArtifactError("Invalid persistent vector-core task ownership.")
            grid = [min(cores, tasks), 1, 1]
        owner_count = partition.get("owner_count")
        if owner_count is not None and (
                type(owner_count) is not int or owner_count < 1
                or (grid_override is None and not persistent
                    and grid[0] != owner_count * tasks)):
            raise ArtifactError("Kernel program grid differs from its task owner count.")
    elif partition is not None:
        raise ArtifactError("Undeclared kernel program task ownership.")
    if check_grid and plain_package_value(spec.get("grid")) != grid:
        raise ArtifactError("Kernel program grid differs from the typed TIR request.")


def _expected_dynamic(spec, codegen):
    dynamic = tuple(codegen["dynamic_argument_indices"])
    bindings = spec.get("argument_bindings")
    if bindings is None:
        return dynamic
    if not isinstance(bindings, (list, tuple)):
        raise ArtifactError("Invalid shared entry argument bindings.")
    count = len(codegen["signature_arguments"])
    indices = []
    for index, binding in enumerate(bindings):
        kind = binding.get("kind")
        if kind == "immediate":
            continue
        source = binding.get("source")
        if kind not in {"argument", "pointer", "scalar_argument"} or type(source) is not int or not 0 <= source < count:
            raise ArtifactError("Shared entry argument binding has no typed signature root.")
        linear_source = binding.get("linear_source")
        if linear_source is not None and (type(linear_source) is not int or not 0 <= linear_source < count):
            raise ArtifactError("Shared entry linear pointer binding has no typed dimension root.")
        if source in dynamic or linear_source in dynamic:
            indices.append(index)
    return tuple(indices)


def _verify_shared_expert_launches(module, raw, runtime_binding):
    try:
        shared_options = shared_expert_launch_options(module, raw, runtime_binding)
    except CodegenError as error:
        raise ArtifactError(str(error)) from error
    for index, spec in enumerate(raw):
        options = shared_options.get(index, {})
        if (spec.get("fork_shared", False) is not options.get("fork_shared", False)
                or spec.get("join_shared", False) is not options.get("join_shared", False)
                or (spec.get("stream_index", 0) == 2) != (options.get("stream_index") == 2)):
            raise ArtifactError("Shared-expert launch differs from its typed fork and join schedule.")


def _pdl_enabled_entries(raw):
    enabled = set()
    disabled = set()
    for spec in raw:
        entry = spec.get("entry_symbol") or spec["symbol"]
        option = spec.get("launch_pdl", False)
        if type(option) is not bool:
            raise ArtifactError("Invalid programmatic launch option.")
        (enabled if option else disabled).add(entry)
    if enabled & disabled:
        raise ArtifactError("Every invocation of a PDL entry must use the same launch option.")
    return enabled


def _verify_static_pdl(module, abi, raw, runtime_binding):
    minimum_major = launch_policy(abi.target_platform).programmatic_launch_minimum_major
    if (minimum_major is None
            or not is_static_pdl_eligible(
                module.metadata, abi.capability_snapshot, runtime_binding, minimum_major=minimum_major,
            )
            or not is_static_pdl_schedule(raw)):
        raise ArtifactError("Static programmatic launch requires an ordinary single-stream schedule.")
    return _pdl_enabled_entries(raw)


def _verify_bounded_pdl(module, abi, raw, runtime_binding=None):
    required = layout_flag(module.metadata, "bounded_programmatic_launch")
    if not required and not (module.metadata.get("prefer_static_pdl") is True and _pdl_enabled_entries(raw)):
        return set()
    if not required or not is_bounded_pdl_bucket(module.metadata):
        if runtime_binding is None:
            raise ArtifactError("Static programmatic launch requires a runtime binding.")
        return _verify_static_pdl(module, abi, raw, runtime_binding)
    minimum_major = launch_policy(abi.target_platform).programmatic_launch_minimum_major
    if (minimum_major is None
            or abi.capability_snapshot.get("supports_pdl") is not True
            or abi.capability_snapshot.get("compute_capability", (0,))[0] < minimum_major):
        raise ArtifactError("Bounded programmatic launch requires a compatible verify bucket.")
    entries = _pdl_enabled_entries(raw)
    if not entries <= pdl_ordered_entries(raw):
        raise ArtifactError("Programmatic launch crosses a stream or synchronization boundary.")
    return entries


def _invocation_key(spec):
    return tuple(spec.get("calls", ())), tuple(spec["call_path"])


def _verify_structured_launch(spec, request, abi, selected, phase_count, message):
    _program_options(spec, request, selected, abi.target_platform, True, structured=True)
    if phase_count != 1:
        # A typed call can project to several source entries with their own
        # grids and warp geometry. Validate each saved phase's source literal.
        return
    if "grid" not in request and request["function"] != abi.entry:
        return
    tasks = spec.get("task_owner_partition", {})
    grid_override = None
    fields = launch_policy(abi.target_platform).vector_core
    if (fields and request.get("tasks_per_owner", 1) > 1
            and tasks.get(fields.selection_fields["num_stages"]) is not None):
        cores = abi.capability_snapshot.get("vector_core_num")
        if type(cores) is int and cores > 0:
            grid_override = [min(cores, request["tasks_per_owner"]), 1, 1]
    _verify_task_owner(spec, request, abi, grid_override=grid_override, check_grid=False)
    screened_argmax = (
        len(request["calls"]) == 1
        and selected.get(request["calls"][0], {}).get("family") == "greedy_sample"
        and selected.get(request["calls"][0], {}).get("variant") == "distributed_argmax"
        and list(spec["grid"]) == [1, 1, 1]
        and spec["num_warps"] == 1
    )
    if spec["num_warps"] != request["num_warps"] and not screened_argmax:
        raise ArtifactError(message)


from flagmega.abi.programs.checks.launch_resource_validation import verify_launch_resources as verify_launch_resources
