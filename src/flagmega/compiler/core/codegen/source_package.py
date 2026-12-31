# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Project a verified execution ABI into source templates."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from copy import deepcopy
from dataclasses import dataclass

from flagmega.abi.memory.descriptor_resources import DescriptorResources
from flagmega.abi.package.call_abi import dynamic_grid_expressions
from flagmega.abi.package.package_descriptor import ExecutionPackageDescriptor
from flagmega.abi.package.package_plan import plain_package_value
from flagmega.abi.package.runtime_binding import DEVICE_CONTEXT_ABI, runtime_dimension_arguments
from flagmega.compiler.core.codegen.call_projection import COUNTER_SLOT_ARGUMENT as COUNTER_SLOT_ARGUMENT
from flagmega.compiler.core.codegen.call_projection import (
    _annotate_wrappers,
    _attach_device_counters,
    _project_entry_schedule,
    _project_entry_signature,
    _project_kernel_calls,
    _thread_device_context,
    _validate_call_targets,
)
from flagmega.compiler.core.codegen.descriptor_binding import (
    _attach_grid_barrier_axis_groups as _attach_grid_barrier_axis_groups,
)
from flagmega.compiler.core.codegen.descriptor_binding import _descriptor_instance_name as _descriptor_instance_name
from flagmega.compiler.core.codegen.descriptor_binding import _device_window_storage as _device_window_storage
from flagmega.compiler.core.codegen.descriptor_binding import (
    _host_tensor_descriptor_specs as _host_tensor_descriptor_specs,
)
from flagmega.compiler.core.codegen.descriptor_binding import (
    _instantiate_descriptor_requests as _instantiate_descriptor_requests,
)
from flagmega.compiler.core.codegen.descriptor_binding import (
    _merge_host_tensor_descriptor_specs as _merge_host_tensor_descriptor_specs,
)
from flagmega.compiler.core.codegen.source_events import (
    _attach_greedy_sample_workspace_slots as _attach_greedy_sample_workspace_slots,
)
from flagmega.compiler.core.codegen.source_events import (
    _dependency_barrier_requirement as _dependency_barrier_requirement,
)
from flagmega.compiler.core.codegen.source_events import _execution_events as _execution_events
from flagmega.compiler.core.codegen.source_events import _expand_entry_events as _expand_entry_events
from flagmega.compiler.core.codegen.source_events import _kernel_source_event as _kernel_source_event
from flagmega.compiler.core.codegen.source_events import _merge_barrier_requirements as _merge_barrier_requirements
from flagmega.compiler.core.codegen.source_events import _substitute as _substitute
from flagmega.compiler.core.codegen.source_events import _trip_scoped_stage_calls as _trip_scoped_stage_calls
from flagmega.compiler.core.codegen.source_mesh import _local_mesh as _local_mesh
from flagmega.compiler.core.codegen.source_mesh import _mesh_context as _mesh_context
from flagmega.compiler.core.codegen.source_mesh import _shared_template_context as _shared_template_context
from flagmega.contracts.codegen import load_source_package_services
from flagmega.ir import IRModule


def _source_binding_signature(binding):
    return tuple(str(value) for value in binding.get("source_signature", binding["signature"]))


def _annotate_platform_source_bindings(services, platform, bindings):
    if services.collect_source_roots is None:
        return ()
    from flagmega.abi.memory.source_roots import annotate_source_binding

    views = tuple(services.collect_source_roots(platform, bindings))
    if not views:
        return ()
    for binding in bindings.values():
        annotate_source_binding(binding, views)
    return views


@dataclass(frozen=True)
class SourcePackageServices:
    prepare_kernel_calls: Callable
    build_pipeline_source_schedule: Callable
    describe_kernel_programs: Callable
    function_call_storage_roots: Callable
    emit_function_call_arguments: Callable
    counter_contract: Callable
    attach_flat_sme_calls: Callable
    add_next_invocation_qkv_prefetch: Callable
    add_split_k_weight_tile_prefetch: Callable
    amd_uniform_parameters: Callable
    trace_plan: Callable
    plan_readonly_layout: Callable
    finish_layout_data: Callable
    select_iluvatar_readonly_layouts: Callable
    # Optional: (platform, runtime bindings) -> derived source-root views.
    # Backends that expose typed pointer roots register their collector here so
    # shared packaging never branches on a platform name.
    collect_source_roots: Callable | None = None


def default_source_services() -> SourcePackageServices:
    return load_source_package_services()


def project_source_package(
    module: IRModule,
    abi: ExecutionPackageDescriptor,
    *,
    services: SourcePackageServices,
    resolve_templates: Callable,
    descriptor_schema: str,
    pool_function_arguments: bool,
    template_target: tuple[str, str] | None = None,
    implementation_parameter_defaults: Mapping[str, Mapping[str, object]] | None = None,
    specialize_readonly_layout: bool = False,
    triton_trace=None,
    readonly_layout_policy=None,
) -> dict[str, object]:
    """Extend the execution ABI with source expressions and program namespaces."""
    platform, architecture = template_target or (abi.target_platform, abi.target_architecture)
    abi = abi.source_data()
    package_plan = abi["package_plan"]
    launch = abi["launch_contract"]
    plan_launch = package_plan["launch"]
    root_schedule = abi["root_schedule"]
    function_names = [abi["entry"], *abi["reachable_functions"]]
    bindings = abi["runtime_bindings"]
    runtime_root_binding = deepcopy(bindings[module.entry])
    source_root_views = _annotate_platform_source_bindings(services, platform, bindings)
    encoded_calls, nvidia_readonly_plan = _project_kernel_calls(
        module,
        abi,
        services,
        bindings,
        function_names,
        platform,
        readonly_layout_policy,
        implementation_parameter_defaults,
    )

    trace_plan = None
    if triton_trace is not None:
        trace_plan = services.trace_plan(module, bindings, encoded_calls, triton_trace)

    cooperative = bool(plan_launch.get("cooperative_grid", False))
    mesh = _mesh_context(launch.get("grid_mesh")) if cooperative else _local_mesh(launch.get("grid_mesh"))
    # A chip/node coordinate comes from the FlagCX runtime context rather
    # than the per-rank Triton launch grid.  Thread that context through every
    # generated wrapper as one tuple of runtime handles so nested calls and
    # kernel helpers observe the same topology without address specialization.
    needs_device_dptr = bool(mesh.get("mesh_requires_device_dptr", False))
    _thread_device_context(bindings, encoded_calls, needs_device_dptr)

    counter_slots = _attach_device_counters(
        module, services, platform, architecture, encoded_calls, function_names, bindings
    )

    # Templates and validators that read a pool by its storage ask for the name runtime
    # binding gave it, since a user argument spelled like the storage may have moved it.
    for function_name, function_calls in encoded_calls.items():
        pool_names = {str(pool["storage"]): str(pool["name"]) for pool in bindings[function_name]["pools"]}
        for call in function_calls:
            call["pool_arguments"] = {
                storage: name for storage, name in pool_names.items() if name in call["arguments"]
            }
    root_binding = bindings[module.entry]
    replicated_block_runtime_pool = any(
        int(pool.get("scope_count", 1)) > 1
        and pool.get("scope") == "block"
        and pool.get("scope_index") == "program_id_x"
        for pool in root_binding["pools"]
    )
    root_signature = list(_source_binding_signature(root_binding))
    dimension_names = list(runtime_dimension_arguments(root_binding).values())
    generated_descriptor_specs = DescriptorResources()
    source_schedule, pipeline_schedule, entry_events = _project_entry_schedule(
        services,
        module,
        bindings,
        encoded_calls,
        generated_descriptor_specs,
        pool_function_arguments,
        cooperative,
        triton_trace,
        platform,
        architecture,
        mesh,
    )

    wrappers = [call for name in function_names for call in encoded_calls[name]]
    _annotate_wrappers(source_schedule, wrappers, encoded_calls)

    grid_barrier_axis_groups = _attach_grid_barrier_axis_groups(
        entry_events,
        source_schedule,
        mesh,
    )
    device_window_storage = _device_window_storage(wrappers, root_binding)
    # Ordinary entries execute one program. Cooperative wrappers retain the
    # chip-local reduction groups derived from their physical buffer ABI;
    # logical mesh_size also counts device/node replicas of the allocation.
    if not cooperative:
        for call in wrappers:
            if call["family"] == "add_norm_stats":
                call["owner_count"] = 1
                call["owner_index"] = "0"
            elif call["family"] == "greedy_sample":
                call["partial_owner_count"] = 1
                call["partial_owner_index"] = "0"

    readonly_layout = None if nvidia_readonly_plan is None else dict(nvidia_readonly_plan.data["device_layout"])
    if platform == "iluvatar" and architecture == "bi_v150" and int(plan_launch["num_warps"]) == 16:
        services.attach_flat_sme_calls(encoded_calls, source_schedule)
        # A shared image must have one canonical weight layout. The
        # decode-only SME repack changes the byte offsets for prefill.
        if specialize_readonly_layout and not module.metadata.get("shared_bucket_readonly"):
            readonly_layout = services.select_iluvatar_readonly_layouts(module, wrappers)
    amd_prefetch = services.add_next_invocation_qkv_prefetch(
        source_schedule["device_functions"] if source_schedule else (),
        encoded_calls,
        platform=platform,
        architecture=architecture,
    )
    if cooperative:
        amd_prefetch = (
            services.add_split_k_weight_tile_prefetch(
                wrappers,
                mesh,
                platform=platform,
                architecture=architecture,
            )
            or amd_prefetch
        )
    _validate_call_targets(platform, architecture, encoded_calls, plan_launch)

    (
        raw_templates,
        kernel_templates,
        descriptor_specs,
        offset_tables,
        signature,
        scalar_arguments,
        typed_signature_arguments,
        typed_signature,
        dynamic_descriptors,
    ) = _project_entry_signature(
        package_plan,
        resolve_templates,
        platform,
        architecture,
        generated_descriptor_specs,
        root_signature,
        source_schedule,
        needs_device_dptr,
        root_binding,
    )

    descriptor = {
        "schema": descriptor_schema,
        "symbol": str(launch["entry"]),
        "grid": [int(value) for value in plan_launch["grid"]],
        "num_warps": int(plan_launch["num_warps"]),
        "dynamic_argument_indices": [
            *range(len(root_binding["arguments"])), *dynamic_descriptors,
            *range(len(signature) - len(dimension_names), len(signature)),
        ],
        "signature_arguments": [name for name in signature],
        "pool_arguments": {str(pool["storage"]): str(pool["name"]) for pool in root_binding["pools"]},
        "typed_signature_arguments": typed_signature_arguments,
        "signature": typed_signature,
        "scalar_arguments": list(scalar_arguments),
        "host_tensor_descriptor_specs": plain_package_value(descriptor_specs),
        "function_offset_tables": plain_package_value(offset_tables),
        "function_schedule": plain_package_value(root_schedule),
        # The logical context is not an external buffer or memory-pool root.
        # Only the generated entry expands it into two runtime scalar handles.
        "runtime_binding": plain_package_value(
            {
                **runtime_root_binding,
                "signature": [
                    name for name in runtime_root_binding["signature"]
                    if name not in {"device_dptr", COUNTER_SLOT_ARGUMENT}
                ],
                **({"source_root_views": list(source_root_views)} if source_root_views else {}),
            }
        ),
        **({"source_root_views": list(source_root_views)} if source_root_views else {}),
        "replicated_block_runtime_pool": replicated_block_runtime_pool,
        "render_calls": wrappers,
        "mtp_state_snapshots": bool(module.metadata.get("mtp_state_snapshots", False)),
        **({"triton_readonly_device_layout": readonly_layout} if readonly_layout is not None else {}),
        **(
            {
                "triton_readonly_layout": services.finish_layout_data(
                    nvidia_readonly_plan, plain_package_value(descriptor_specs)
                )
            }
            if nvidia_readonly_plan is not None
            else {}
        ),
        "entry_events": entry_events,
        "pipeline_schedule": pipeline_schedule,
        "device_functions": source_schedule["device_functions"] if source_schedule else [],
        "amd_prefetch": amd_prefetch,
        **({"counter_slots": counter_slots, "counter_slot_argument": COUNTER_SLOT_ARGUMENT} if counter_slots else {}),
        "amd_uniform_parameters": services.amd_uniform_parameters(platform, architecture),
        "use_tle": pipeline_schedule is not None or cooperative,
        "kernel_templates": kernel_templates,
        "kernel_template_specs": plain_package_value(raw_templates),
        "platform": platform,
        "singleton_mesh_axis_is_static": bool(
            module.metadata.get("target_capability", {}).get("singleton_mesh_axis_is_static", False)
        ),
        "supports_device_barrier": bool(
            module.metadata.get("target_capability", {}).get("supports_device_barrier", True)
        ),
        "tile_grid_stride": bool(
            module.metadata.get("target_capability", {}).get("tile_grid_stride", False)
        ),
        "target_architecture": architecture,
        "distributed_entry": cooperative,
        "distributed_device_dptr": needs_device_dptr,
        "device_context_abi": DEVICE_CONTEXT_ABI if needs_device_dptr else None,
        # A kernel that reads a peer chip's instance addresses it inside the
        # FlagCX symmetric window, so the runtime has to register this pool
        # itself rather than a placeholder allocation.
        "device_window_storage": device_window_storage,
        "grid_barrier_axis_groups": grid_barrier_axis_groups,
        **mesh,
        **_shared_template_context(wrappers),
    }
    if trace_plan is not None:
        trace_plan.finish(descriptor)
    descriptor.update(services.describe_kernel_programs(module, package_plan, descriptor))
    if dimension_names:
        from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe

        for spec in descriptor.get("kernels", ()):
            if "launch_recipe" in spec:
                grid = dynamic_grid_expressions(TaskLaunchRecipe.from_data(spec["launch_recipe"]))
                if grid is not None:
                    spec["dynamic_grid_expressions"] = grid
    if "persistent_window_resources" in module.metadata:
        from flagmega.ir.schemas.persistent_window import plan_window_resources

        descriptor["persistent_window_resources"] = plan_window_resources(
            module.metadata["persistent_window_resources"],
            root_binding["pools"],
            descriptor.get("kernels"),
            device_window_storage,
        )
    return descriptor
