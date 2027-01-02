# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Project execution ABI signatures, calls, and schedules."""

from __future__ import annotations

from flagmega.abi.package.dim_format import emit_triton_scalar_type
from flagmega.abi.package.runtime_binding import (
    DEVICE_CONTEXT_ARGUMENTS,
    DEVICE_CONTEXT_HANDLES,
    DEVICE_CONTEXT_MODE,
    runtime_dimension_arguments,
)
from flagmega.abi.programs.counter_lifetime import (
    call_writes_published_before_next_statement,
    counter_call_is_grid_fenced,
)
from flagmega.compiler.core.codegen.block_scaled_precision import block_scaled_precision_supports_target
from flagmega.compiler.core.codegen.descriptor_binding import (
    _host_tensor_descriptor_specs,
    _instantiate_descriptor_requests,
    _merge_host_tensor_descriptor_specs,
)
from flagmega.compiler.core.codegen.source_events import (
    _attach_greedy_sample_workspace_slots,
    _expand_entry_events,
    _kernel_source_event,
    _trip_scoped_stage_calls,
)
from flagmega.errors import CodegenError

COUNTER_SLOT_ARGUMENT = "_flagmega_counters"


def _project_entry_signature(
    package_plan,
    resolve_templates,
    platform,
    architecture,
    generated_descriptor_specs,
    root_signature,
    source_schedule,
    needs_device_dptr,
    root_binding,
):
    raw_templates = package_plan.get("kernel_templates")
    if not isinstance(raw_templates, (tuple, list)):
        raise CodegenError("TIR package plan has no kernel-template closure.")
    kernel_templates = resolve_templates(raw_templates, platform, architecture)
    descriptor_specs = _merge_host_tensor_descriptor_specs(
        _host_tensor_descriptor_specs(package_plan, root_signature),
        tuple(generated_descriptor_specs),
        root_signature,
    )
    descriptor_names = [str(value["name"]) for value in descriptor_specs]
    offset_tables = source_schedule["function_offset_tables"] if source_schedule else []
    entry_signature = [
        field for name in root_signature for field in (DEVICE_CONTEXT_ARGUMENTS if name == "device_dptr" else (name,))
    ]
    dimensions = runtime_dimension_arguments(root_binding).values()
    signature = [*entry_signature, *descriptor_names, *(table["name"] for table in offset_tables), *dimensions]
    if len(signature) != len(set(signature)):
        raise CodegenError(
            "TIR entry ABI requires unique argument names across buffers, "
            "device context, descriptors and function offset tables."
        )
    scalar_arguments = {
        str(value["name"]): str(value["scalar_dtype"])
        for value in root_binding["arguments"]
        if value.get("runtime_value_kind") == "scalar"
    }
    scalar_arguments.update(dict.fromkeys(dimensions, "int32"))
    if needs_device_dptr:
        scalar_arguments.update({name: "int64" for name in DEVICE_CONTEXT_HANDLES})
    typed_signature_arguments = [
        f"{name}: tl.constexpr" if needs_device_dptr and name == DEVICE_CONTEXT_MODE else name for name in signature
    ]
    typed_signature = ",\n    ".join(
        f"{name}: {emit_triton_scalar_type(scalar_arguments[name])}"
        if name in scalar_arguments and name not in dimensions else typed_name
        for name, typed_name in zip(signature, typed_signature_arguments, strict=True)
    )
    external_names = {str(value["name"]) for value in root_binding["arguments"]}
    descriptor_base = len(entry_signature)
    dynamic_descriptors = [
        descriptor_base + index for index, spec in enumerate(descriptor_specs) if str(spec["source"]) in external_names
    ]
    return (
        raw_templates,
        kernel_templates,
        descriptor_specs,
        offset_tables,
        signature,
        scalar_arguments,
        typed_signature_arguments,
        typed_signature,
        dynamic_descriptors,
    )


def _validate_call_targets(platform, architecture, encoded_calls, plan_launch):
    if platform != "nvidia":
        for calls in encoded_calls.values():
            for call in calls:
                if call.get("arithmetic") == "chunk_bf16" or call.get("request_prefill") is not None:
                    raise CodegenError("KDA chunk_bf16 requires NVIDIA PTX fast math.")
                if call.get("family") == "rotary_embedding" and call.get("parameters", {}).get("bounded_accurate_trig"):
                    raise CodegenError("Bounded accurate rotary trigonometry requires NVIDIA PTX.")
                if any(
                    call.get(key)
                    for key in (
                        "iq4_xs_dp4a",
                        "iq4_schedule",
                        "q6_k_dp4a",
                        "q6_k_dp4a_prequantized",
                        "q5_k_dp4a",
                        "q5_k_dp4a_v2",
                        "q5_k_dp4a_v3",
                        "q5_k_dp4a_v4",
                    )
                ):
                    raise CodegenError("The selected quantized kernel requires NVIDIA PTX.")
    if (platform != "nvidia" or architecture != "sm90") and any(
        call.get("decode_schedule") == "bf16_mma" for calls in encoded_calls.values() for call in calls
    ):
        raise CodegenError("DSA bf16_mma requires the NVIDIA SM90 target.")
    if (platform != "nvidia" or architecture != "sm90") and any(
        call.get("kda_reduction_layout") == "warp_k" for calls in encoded_calls.values() for call in calls
    ):
        raise CodegenError("KDA warp_k requires the NVIDIA SM90 target.")
    if (platform != "nvidia" or architecture != "sm90") and any(
        call.get("norm_stats_reduction_algorithm") == "fma_1024" for calls in encoded_calls.values() for call in calls
    ):
        raise CodegenError("NormStats fma_1024 requires the NVIDIA SM90 target.")
    if (platform != "nvidia" or architecture != "sm90") and any(
        call.get("norm_stats_reduction_layout") == "contiguous_8" or call.get("norm_partial_reduction") == "global_tree"
        for calls in encoded_calls.values()
        for call in calls
    ):
        raise CodegenError("Contiguous NormStats/global-tree finalization requires the NVIDIA SM90 target.")
    if int(plan_launch["num_warps"]) < 2 and any(
        call.get("norm_stats_reduction_algorithm") == "fma_1024" for calls in encoded_calls.values() for call in calls
    ):
        raise CodegenError("NormStats fma_1024 requires at least two compute warps.")
    # A resumed raw TIR call also has to satisfy the approximation's target
    # contract; candidate filtering alone cannot protect this entry point.
    if any(
        not block_scaled_precision_supports_target(call.get("semantic_attrs", {}), platform, architecture)
        for calls in encoded_calls.values()
        for call in calls
    ):
        raise CodegenError("SM90 reciprocal activation quantization requires the NVIDIA SM90 target.")


def _annotate_wrappers(source_schedule, wrappers, encoded_calls):
    device_function_names = (
        {definition["function"] for definition in source_schedule.get("device_functions", ())}
        if source_schedule is not None
        else set()
    )
    for name, calls in encoded_calls.items():
        for call in calls:
            call["device_function_parent"] = name in device_function_names
    # A stage the schedule invokes once per loop trip shares one pipe instance
    # across trips, so its template renders a trip-base offset and leaves the
    # stream open; mark those wrappers before any template sees them.
    if source_schedule is not None:
        trip_scoped, trip_dynamic = _trip_scoped_stage_calls(source_schedule)
        for call in wrappers:
            call_id = str(call.get("call"))
            if call_id in trip_scoped:
                call["trip_scoped_pipe"] = True
            if call_id in trip_dynamic:
                call["trip_scoped_dynamic"] = True


def _source_binding_signature(binding):
    return tuple(str(value) for value in binding.get("source_signature", binding["signature"]))


def _project_entry_schedule(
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
):
    bindings = {
        name: {
            **binding,
            "signature": [*_source_binding_signature(binding), *runtime_dimension_arguments(binding).values()],
        }
        for name, binding in bindings.items()
    }
    root_signature = bindings[module.entry]["signature"]
    root_actuals = {str(name): str(name) for name in root_signature}
    root_storage = {str(name): (str(name), 0) for name in root_signature}
    source_schedule = services.build_pipeline_source_schedule(
        module,
        bindings,
        encoded_calls,
        lambda function_name, call, actuals, storage, path, descriptor_specs: _kernel_source_event(
            call,
            actuals,
            storage,
            descriptor_specs,
            path,
            memory_dependencies=(),
        ),
        _instantiate_descriptor_requests,
        pool_function_arguments=pool_function_arguments,
        reuse_cta_pipes=(
            cooperative
            and pool_function_arguments
            and triton_trace is None
            and platform == "nvidia"
            and architecture == "sm90"
            and not mesh.get("mesh_requires_device_dptr")
        ),
    )
    pipeline_schedule = source_schedule if source_schedule and source_schedule["stages"] else None
    if source_schedule is not None:
        generated_descriptor_specs.extend(source_schedule["host_tensor_descriptor_specs"])
    entry_events = (
        _expand_entry_events(
            module,
            module.entry,
            bindings,
            encoded_calls,
            root_actuals,
            (),
            root_storage,
            generated_descriptor_specs,
            (),
            services=services,
        )
        if source_schedule is None
        else source_schedule["consumer_events"]
    )
    return source_schedule, pipeline_schedule, entry_events


def _attach_device_counters(module, services, platform, architecture, encoded_calls, function_names, bindings):
    # Template-requested device counters (see TritonTemplateRegistry.counter_slots)
    # reach only the calls that use them and the functions on paths to those.
    # Each call gets its own counters, and only when the execution IR proves that
    # a grid-wide barrier separates its executions (counter_lifetime); a call
    # without that proof gets no counter_base and must not use counters.
    counters_per_call, counter_families = services.counter_contract(platform, architecture)
    if counters_per_call < 0:
        raise CodegenError("A template registry requested a negative number of counters.")
    counter_slots = 0
    counter_users = set()
    for name, calls in encoded_calls.items():
        for call in calls:
            if str(call.get("family")) in counter_families and counter_call_is_grid_fenced(
                module, name, str(call.get("call", ""))
            ):
                call["counter_base"] = counter_slots
                counter_slots += counters_per_call
                # Whether blocks may write rows other blocks own (the tile queue).
                call["writes_published"] = call_writes_published_before_next_statement(
                    module, name, str(call.get("call", ""))
                )
                counter_users.add(name)
    while True:
        callers = {
            name
            for name in function_names
            if name not in counter_users
            and any(
                event["kind"] == "function_call" and str(event["callee"]) in counter_users
                for event in bindings[name]["call_abi"]["events"]
            )
        }
        if not callers:
            break
        counter_users |= callers
    if module.entry not in counter_users:
        counter_slots = 0
        counter_users = set()
        for calls in encoded_calls.values():
            for call in calls:
                call.pop("counter_base", None)
                call.pop("writes_published", None)
    for name in counter_users:
        bindings[name]["signature"] = [*bindings[name]["signature"], COUNTER_SLOT_ARGUMENT]
        for call in encoded_calls[name]:
            if "counter_base" not in call:
                continue
            descriptor_parameters = tuple(call.get("descriptor_parameters", ()))
            pointer_count = len(call["arguments"]) - len(descriptor_parameters)
            call["arguments"] = [
                *call["arguments"][:pointer_count],
                COUNTER_SLOT_ARGUMENT,
                *call["arguments"][pointer_count:],
            ]
            call["signature"] = ", ".join(call["arguments"])
    return counter_slots


def _thread_device_context(bindings, encoded_calls, needs_device_dptr):
    if needs_device_dptr:
        for binding in bindings.values():
            binding["signature"] = [*binding["signature"], "device_dptr"]
        for calls in encoded_calls.values():
            for call in calls:
                descriptor_parameters = tuple(call.get("descriptor_parameters", ()))
                pointer_count = len(call["arguments"]) - len(descriptor_parameters)
                pointer_arguments = list(call["arguments"][:pointer_count])
                descriptors = list(call["arguments"][pointer_count:])
                if "device_dptr" not in pointer_arguments:
                    pointer_arguments.append("device_dptr")
                call["arguments"] = [*pointer_arguments, *descriptors]
                call["signature"] = ", ".join(call["arguments"])


def _with_implementation_parameter_defaults(kernel_calls, defaults_by_implementation):
    """Fill parameters absent from an older checkpoint before call encoding."""
    if not defaults_by_implementation:
        return kernel_calls
    result = []
    for call in kernel_calls:
        defaults = defaults_by_implementation.get(call.get("implementation"))
        if not defaults:
            result.append(call)
            continue
        result.append({
            **call,
            "parameters": {**defaults, **call.get("parameters", {})},
        })
    return tuple(result)


def _with_readonly_weight_preloads(module, calls_by_function):
    """Prove the caller closure of inputs considered for early weight loads."""
    requested = any(call.get("parameters", {}).get("pdl_weight_preload")
                    for calls in calls_by_function.values() for call in calls)
    if not requested:
        return calls_by_function

    from flagmega.abi.memory.readonly_layout import readonly_roots
    from flagmega.ir import verify_buffer_plan

    plan = verify_buffer_plan(module)
    readonly = {}
    projected = {}
    for name, calls in calls_by_function.items():
        output = []
        for call in calls:
            if call.get("parameters", {}).get("pdl_weight_preload"):
                roots = []
                for field in call["inputs"]:
                    for binding in field["buffers"]:
                        actual = binding["actual"]
                        if actual not in readonly:
                            readonly[actual] = bool(readonly_roots(plan, plan.buffer_map[actual]))
                        if readonly[actual]:
                            roots.append(actual)
                call = {**call, "readonly_inputs": tuple(roots)}
            output.append(call)
        projected[name] = tuple(output)
    return projected


def _project_kernel_calls(
    module,
    abi,
    services,
    bindings,
    function_names,
    platform,
    readonly_layout_policy,
    implementation_parameter_defaults=None,
):
    owned_origins = abi["owned_pool_origins"]
    prepare_kernel_calls = services.prepare_kernel_calls
    kernel_calls = {
        name: _with_implementation_parameter_defaults(
            bindings[name]["call_abi"]["kernel_calls"], implementation_parameter_defaults
        )
        for name in function_names
    }
    kernel_calls = _with_readonly_weight_preloads(module, kernel_calls)
    encoded_calls = {
        name: prepare_kernel_calls(
            kernel_calls[name],
            function_name=name,
            owned_pool_origins=owned_origins.get(name),
            platform=platform,
            runtime_dimensions=runtime_dimension_arguments(bindings[name]),
        )
        for name in function_names
    }
    nvidia_readonly_plan = None
    if readonly_layout_policy is not None:
        nvidia_readonly_plan = services.plan_readonly_layout(
            module, (call for calls in encoded_calls.values() for call in calls), readonly_layout_policy
        )
        encoded_calls = {
            name: prepare_kernel_calls(
                kernel_calls[name],
                function_name=name,
                readonly_device_views=nvidia_readonly_plan.views,
                platform=platform,
                runtime_dimensions=runtime_dimension_arguments(bindings[name]),
                owned_pool_origins=owned_origins.get(name),
            )
            for name in function_names
        }
    for calls in encoded_calls.values():
        for call in calls:
            if call["family"] == "greedy_sample" and call["variant"] == "distributed_argmax":
                _attach_greedy_sample_workspace_slots(call)
    return encoded_calls, nvidia_readonly_plan
