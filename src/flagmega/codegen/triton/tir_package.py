# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Render a bufferized TIR function graph without model reconstruction."""

from __future__ import annotations

import re
from collections.abc import Mapping
from math import prod

from flagmega.codegen.triton.layout.amd_uniform_parameters import (
    add_uniform_parameter_prologue,
    amd_uniform_parameters,
    skipped_symbols,
)
from flagmega.codegen.triton.layout.amd_prefetch import (
    add_next_invocation_qkv_prefetch,
    add_split_k_weight_tile_prefetch,
)
from flagmega.codegen.triton.programs.function_call import (
    emit_function_call_arguments,
)
from flagmega.codegen.triton.programs.function_schedule import (
    describe_function_schedule,
    memory_barriers_for_function,
)
from flagmega.codegen.triton.kernel_call_renderers import (
    prepare_kernel_calls,
)
from flagmega.codegen.triton.package_plan import (
    plain_package_value,
    require_package_plan,
)
from flagmega.codegen.triton.layout.physical_access import emit_triton_scalar_type
from flagmega.codegen.triton.programs.pipeline_source import (
    build_pipeline_source_schedule,
    function_call_storage_roots,
)
from flagmega.codegen.triton.abi.runtime_binding import (
    DEVICE_CONTEXT_ABI,
    DEVICE_CONTEXT_ARGUMENTS,
    DEVICE_CONTEXT_HANDLES,
    DEVICE_CONTEXT_MODE,
    describe_function_runtime_binding,
)
from flagmega.codegen.triton.programs.counter_lifetime import (
    call_writes_published_before_next_statement,
    counter_call_is_grid_fenced,
)
from flagmega.codegen.triton.templates import (
    COUNTER_SLOT_ARGUMENT,
    KernelTemplateSpec,
    TritonTemplateRegistry,
    module_template_target,
)
from flagmega.errors import CodegenError, IRVerificationError
from flagmega.ir import IRModule, execution_calls_of, verify_buffer_plan, verify_module
from flagmega.ir.ops.math._block_scaled import block_scaled_precision_supports_target

from .descriptors.descriptor_resources import DescriptorResources
from .programs.kernel_programs import describe_kernel_programs


TIR_PACKAGE_DESCRIPTOR_SCHEMA = "flagmega.triton-package-descriptor/v1"


def describe_tir_package(
    module: IRModule, *, pool_function_arguments: bool = True,
    specialize_readonly_layout: bool = False,
    triton_trace=None,
    readonly_layout_policy=None,
) -> dict[str, object]:
    """Derive source-generation facts solely from executable TIR contracts.

    ``pool_function_arguments`` forwards the reusable-function calling
    convention to the source schedule; see
    ``build_pipeline_source_schedule``. A backend whose device functions take
    one pointer per buffer clears it.

    ``specialize_readonly_layout`` enables Triton's proved device weight
    addresses. C++ describes canonical calls here and selects its own layout
    later, so sharing this descriptor builder does not repack its pool twice.
    """

    try:
        verify_module(module)
    except IRVerificationError as error:
        raise CodegenError(
            str(error), stage=error.stage, node_id=error.node_id
        ) from error
    if module.metadata.get('target') == 'metax-c550':
        from flagmega.targets.metax.options import reject_retired_metadata

        reject_retired_metadata(module.metadata, error=CodegenError)
    verify_buffer_plan(module)
    codegen_backend = module.metadata.get('codegen_backend', 'triton')
    if codegen_backend == 'triton-tle' and (module_template_target(module) != ('metax', 'c550')
                                           or type(module.metadata.get('emit_logits')) is not bool):
        raise CodegenError('C550 triton-tle IR must bind its output mode before lowering.')
    if readonly_layout_policy is None and module.metadata.get('metax_readonly_layout'):
        from flagmega.codegen.readonly_layout_policy import ReadonlyLayoutPolicy
        readonly_layout_policy = ReadonlyLayoutPolicy(kind='metax_ggml_soa_v1')
    package_plan = require_package_plan(module, "tir_call_graph")
    launch = module.metadata.get("launch_contract")
    if not isinstance(launch, Mapping):
        raise CodegenError(
            "Bufferized TIR has no target launch contract.", stage=module.stage
        )
    plan_launch = package_plan.get("launch")
    if not isinstance(plan_launch, Mapping):
        raise CodegenError("TIR package plan has no launch resource contract.")

    call_abi_cache: dict[str, dict[str, object]] = {}
    root_schedule = describe_function_schedule(
        module,
        call_abi_cache=call_abi_cache,
    )
    function_names = [module.entry, *root_schedule["reachable_functions"]]
    bindings = {
        name: describe_function_runtime_binding(
            module,
            function_name=name,
            call_abi=call_abi_cache.get(name),
        )
        for name in function_names
    }
    from .abi.function_pool_abi import bank_row_strides, function_pool_origins
    owned_origins = (function_pool_origins(
        bindings, bank_row_strides(module, verify_buffer_plan(module)), entry=module.entry)
        if pool_function_arguments else {})
    separate_cache_writers = module.metadata.get('metax_separate_cache_writers', False)
    if type(separate_cache_writers) is not bool or (separate_cache_writers and (
            module_template_target(module) != ('metax', 'c550')
            or module.metadata.get('floating_point_contract') != 'strict')):
        raise CodegenError('Separate cache writers are a strict C550-only recipe option.')

    def kernel_calls(name):
        calls = bindings[name]["call_abi"]["kernel_calls"]
        if module_template_target(module) != ('metax', 'c550'):
            return calls
        return tuple(
            {**c, 'metax_separate_cache_writers': True}
            if separate_cache_writers and c.get('family') == 'gather_reduce_qkv_rope_with_cache'
            else {**c, 'metax_writer_election': True} if c.get('family') == 'paged_attention_combine'
            else c for c in calls
        )

    encoded_calls = {
        name: prepare_kernel_calls(
            kernel_calls(name),
            function_name=name,
            owned_pool_origins=owned_origins.get(name),
        )
        for name in function_names
    }
    platform, architecture = module_template_target(module)
    metax_ordinary = (platform, architecture) == ('metax', 'c550')
    metax_soa = None
    q5_mtile = module.metadata.get('metax_q5_mtile') is True or module.metadata.get('metax_dense_xpose') is True
    if readonly_layout_policy is not None:
        from flagmega.codegen.readonly_layout_policy import validate_option
        validate_option(readonly_layout_policy, target=module.metadata['target'],
                        codegen_backend=codegen_backend, emit_executable=True)
    if metax_ordinary and triton_trace is not None:
        raise CodegenError('C550 ordinary codegen does not support native tracing.')
    nvidia_readonly_plan = None
    if readonly_layout_policy is not None and metax_ordinary:
        from flagmega.codegen.triton.layout.metax_readonly_layout import select_ggml_soa
        calls = tuple(call for group in encoded_calls.values() for call in group)
        compact_kquant = any(c.get('leaf', {}).get('compact_q8k_elements') for c in calls)
        exact_order = module.metadata.get('metax_soa_exact') is True
        exact_formats = module.metadata.get('metax_soa_exact_formats')
        if module.metadata.get('metax_soa_head_only') is True:
            exact_formats = ()
        fast_integer = not exact_order and (compact_kquant or module.metadata.get('metax_soa_fast_q8') is True)
        if (module.metadata.get('speculative_decode_phase') or module.metadata.get('metax_full_soa') is True
                or compact_kquant):
            for call in calls:
                family, leaf = call['family'], call.get('leaf', {})
                encoding, width = leaf.get('encoding'), leaf.get('k', 0)
                batch = leaf.get('batch', 1)
                if (family.removesuffix('_batch') not in readonly_layout_policy.families
                        or call.get('second_routed') or width < 256 or width % 256
                        or leaf.get('load_rounding', 'none') not in ('none', 'bf16')):
                    continue
                if (encoding, width, leaf.get('n')) == ('Q6_K', 2048, 248320):
                    call['supports_metax_soa'] = True
                    leaf['metax_soa_rows'] = 4
                    if exact_order:
                        call['metax_head_reference_order'] = True
                elif exact_order and exact_formats is not None and encoding not in exact_formats:
                    continue
                elif (encoding == 'Q8_0' and leaf.get('compact_q8_integer') and batch <= 8
                      and (fast_integer or width & (width - 1) == 0)
                      and (not exact_order or (width, leaf.get('rows_per_cta', 4)) == (8192, 2))):
                    call.update(supports_metax_soa=True, metax_soa_q8_order=True)
                    if fast_integer:
                        call['metax_soa_q8_fast'] = True
                elif encoding in ('Q5_K', 'Q6_K', 'Q4_K', 'IQ4_XS', 'Q8_0') and (
                        (batch <= 8 or (q5_mtile
                          and encoding == 'Q5_K' and width == 4096 and batch in (12, 16)
                          and leaf.get('compact_q8k_elements'))) and not leaf.get('compact_q8_elements') and leaf.get('row_panels', 1) == 1):
                    slab = (2048 if batch < 5 and width % 2048 == 0 else 1024 if width % 1024 == 0
                            else 512 if width % 512 == 0 else 256)
                    if (not exact_order and encoding in ('Q5_K', 'Q6_K', 'Q4_K', 'IQ4_XS')
                            and (fast_integer
                                 or (call.get('metax_prepared_q8') == 'q8_k_signed_max_f32_scale'
                                     and leaf.get('load_rounding', 'none') == 'none'
                                     and (1 if batch == 1 else 4 if batch <= 4 else 8) * slab <= 16384))):
                        call.update(supports_metax_soa=True, metax_soa_fp32=True, metax_soa_integer=True)
                        if module.metadata.get('metax_soa_pair_k') is True and (width == 256 or width % 512 == 0):
                            call['metax_soa_pair'] = True
                    else:
                        call.update(supports_metax_soa=True, metax_soa_fp32=True)
        metax_soa = select_ggml_soa(module, calls, readonly_layout_policy)
        for call in calls:
            leaf = call.get('leaf', {})
            if call['family'] in ('decode_hc_down_low_prepare_batch', 'decode_hc_up_collapse_prepare_batch') and (
                    not call.get('metax_soa_weights') or not leaf.get('owned_input_compact')):
                raise CodegenError('Owned HC reader requires verified packed activation and SoA weight.')
            if call['family'] == 'decode_hc_low_up_collapse_prepare_batch' and not call.get('metax_soa_weights'):
                raise CodegenError('Fused HC low/up requires a verified SoA weight.')
            if call.get('metax_mma_expert_table') and (not call.get('metax_soa_weights')
                    or not leaf.get('compact_q8k_elements') or module.metadata.get('metax_soa_mma') is not True):
                raise CodegenError('Grouped MoE requires a closed compact SoA MMA reader.')
            if (q5_mtile and call.get('metax_soa_weights')
                    and call['family'] == 'ggml_matvec_batch' and leaf.get('encoding') == 'Q5_K'
                    and leaf.get('k') == 4096 and leaf.get('n') == 2048
                    and leaf.get('compact_q8k_elements') and leaf.get('batch') in (4, 8, 12, 16)):
                call.update(metax_q5_mtile=True, metax_mma_panels=1, metax_register_capped=True)
                roots = call.get('metax_soa_reader_roots', ())
                if (module.metadata.get('metax_soa_panel16') is True and leaf['batch'] in (4, 8)
                        and len(roots) == 1
                        and roots[0].split('.', 1)[0] == 'w_blk_40_nextn_eh_proj_weight'):
                    call['metax_nextn_eh_matrix'] = True
        if module.metadata.get('metax_dense_xpose') is True or module.metadata.get('metax_wide_q5_xpose') is True:
            for call in calls:
                if (not call.get('metax_soa_weights') or call.get('metax_q5_mtile')
                        or call['family'] not in ('ggml_matvec', 'ggml_matvec_batch')):
                    continue
                leaf = call['leaf']
                n, k, batch = leaf['n'], leaf['k'], leaf.get('batch', 1)
                if batch not in (1, 2, 3, 4):
                    continue
                compact_q5 = leaf['encoding'] == 'Q5_K' and leaf.get('compact_q8k_elements')
                compact_q8 = leaf['encoding'] == 'Q8_0' and leaf.get('compact_q8_integer')
                if module.metadata.get('metax_wide_q5_xpose') is True and compact_q5 and k == 8192:
                    # The bounded row-panel reader masks its tail, and keeps
                    # SoA-v1 storage. HC inject weights have 260 rows.
                    call['metax_wide_q5_xpose'] = True
                elif n % 16:
                    continue
                elif (module.metadata.get('metax_dense_xpose') is True and (
                        (compact_q5 and k in (2048, 4096)) or (compact_q8 and k in (512, 2048, 4096)))):
                    call.update(metax_dense_xpose=True, metax_xpose_split=4)
                if compact_q5 and (call.get('metax_dense_xpose') or call.get('metax_wide_q5_xpose')):
                    if module.metadata.get('metax_q5_bounded') is True:
                        call['metax_q5_bounded'] = True
        if module.metadata.get('metax_soa_mma') is True:
            for call in calls:
                if not call.get('metax_soa_weights'):
                    continue
                leaf = call['leaf']
                encoding, n, k = leaf['encoding'], leaf['n'], leaf['k']
                weight = next(arg['buffers'][0]['actual'] for arg in call['inputs'] if arg['formal'] == 'weight')
                if weight.startswith('w_blk_40_') or leaf.get('batch', 1) not in (1, 2, 3, 4):
                    continue
                routed = call['family'].startswith('ggml_routed_matvec')
                panels = None
                if routed and leaf.get('compact_q8k_elements'):
                    if encoding == 'IQ4_XS' and not leaf.get('distinct_inputs'):
                        panels = 1
                    elif encoding == 'Q4_K' and (n, k) == (2048, 512):
                        panels = 4
                elif not routed:
                    if encoding == 'Q5_K' and leaf.get('compact_q8k_elements') and n >= 4096 and k >= 2048:
                        panels = 4
                    elif encoding == 'Q8_0' and leaf.get('compact_q8_integer'):
                        if n >= 8192 or ('ffn_gate_shexp_weight' in weight or 'ffn_up_shexp_weight' in weight):
                            panels = 1
                if panels is not None:
                    call.update(metax_soa_mma=True, metax_mma_panels=panels)
                    if (routed and call.get('metax_mma_expert_table')
                            and module.metadata.get('metax_grouped_xpose') is True
                            and (encoding, k, bool(leaf.get('distinct_inputs'))) in (
                                ('IQ4_XS', 2048, False), ('Q4_K', 512, True))):
                        call['metax_grouped_xpose'] = True
                    if module.metadata.get('metax_register_capped') is True:
                        call['metax_register_capped'] = True

    elif readonly_layout_policy is not None:
        from .layout.nvidia_readonly_layout import plan_readonly_layout, finish_layout_data
        nvidia_readonly_plan = plan_readonly_layout(module, (call for calls in encoded_calls.values()
                                                             for call in calls), readonly_layout_policy)
        encoded_calls = {
            name: prepare_kernel_calls(bindings[name]["call_abi"]["kernel_calls"], function_name=name,
                                       readonly_device_views=nvidia_readonly_plan.views,
                                       owned_pool_origins=owned_origins.get(name))
            for name in function_names
        }
    for calls in encoded_calls.values():
        for call in calls:
            if call["family"] == "greedy_sample" and call["variant"] == "distributed_argmax":
                _attach_greedy_sample_workspace_slots(call)
    if metax_ordinary and codegen_backend == 'triton-tle' and module.metadata.get('metax_stream_hnorm') is True:
        for function_calls in encoded_calls.values():
            for call in function_calls:
                leaf = call.get('leaf', {})
                if call['family'] == 'decode_grouped_rms' and leaf.get('width') == 8192 and not leaf.get('gated_prepare'):
                    call['metax_stream_hnorm'] = True
    trace_plan = None
    if triton_trace is not None:
        from .programs.trace_config import TracePlan
        trace_plan = TracePlan(module, bindings, encoded_calls, triton_trace)
    _verify_package_call_closure(package_plan, bindings)

    cooperative = bool(plan_launch.get("cooperative_grid", False))
    mesh = (
        _mesh_context(launch.get("grid_mesh"))
        if cooperative
        else _local_mesh(launch.get("grid_mesh"))
    )
    # A chip/node coordinate comes from the FlagCX runtime context rather
    # than the per-rank Triton launch grid.  Thread that context through every
    # generated wrapper as one tuple of runtime handles so nested calls and
    # kernel helpers observe the same topology without address specialization.
    needs_device_dptr = bool(mesh.get("mesh_requires_device_dptr", False))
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
    # Template-requested device counters (see TritonTemplateRegistry.counter_slots)
    # reach only the calls that use them and the functions on paths to those.
    # Each call gets its own counters, and only when the execution IR proves that
    # a grid-wide barrier separates its executions (counter_lifetime); a call
    # without that proof gets no counter_base and must not use counters.
    registry = TritonTemplateRegistry()
    template_target = module_template_target(module)
    counters_per_call = int(registry.counter_slots(*template_target))
    if counters_per_call < 0:
        raise CodegenError("A template registry requested a negative number of counters.")
    counter_families = frozenset(registry.counter_families(*template_target)) if counters_per_call else frozenset()
    counter_slots = 0
    counter_users = set()
    for name, calls in encoded_calls.items():
        for call in calls:
            if (str(call.get("family")) in counter_families
                    and counter_call_is_grid_fenced(module, name, str(call.get("call", "")))):
                call["counter_base"] = counter_slots
                counter_slots += counters_per_call
                # Whether blocks may write rows other blocks own (the tile queue).
                call["writes_published"] = call_writes_published_before_next_statement(
                    module, name, str(call.get("call", "")))
                counter_users.add(name)
    while True:
        callers = {
            name for name in function_names
            if name not in counter_users and any(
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
                *call["arguments"][:pointer_count], COUNTER_SLOT_ARGUMENT,
                *call["arguments"][pointer_count:],
            ]
            call["signature"] = ", ".join(call["arguments"])

    # Templates and validators that read a pool by its storage ask for the name runtime
    # binding gave it, since a user argument spelled like the storage may have moved it.
    for function_name, function_calls in encoded_calls.items():
        pool_names = {str(pool["storage"]): str(pool["name"]) for pool in bindings[function_name]["pools"]}
        for call in function_calls:
            call["pool_arguments"] = {
                storage: name for storage, name in pool_names.items() if name in call["arguments"]}
    root_binding = bindings[module.entry]
    replicated_block_runtime_pool = any(
        int(pool.get("scope_count", 1)) > 1
        and pool.get("scope") == "block"
        and pool.get("scope_index") == "program_id_x"
        for pool in root_binding["pools"]
    )
    root_signature = [str(value) for value in root_binding["signature"]]
    generated_descriptor_specs = DescriptorResources()
    root_actuals = {str(name): str(name) for name in root_signature}
    root_storage = {
        str(name): (str(name), 0) for name in root_signature
    }
    source_schedule = build_pipeline_source_schedule(
        module,
        bindings,
        encoded_calls,
        lambda function_name, call, actuals, storage, path, descriptor_specs: (
            _kernel_source_event(
                call,
                actuals,
                storage,
                descriptor_specs,
                path,
                memory_dependencies=(),
            )
        ),
        _instantiate_descriptor_requests,
        pool_function_arguments=pool_function_arguments,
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
        )
        if source_schedule is None
        else source_schedule["consumer_events"]
    )
    wrappers = [
        call
        for name in function_names
        for call in encoded_calls[name]
    ]
    device_function_names = {
        definition["function"]
        for definition in source_schedule.get("device_functions", ())
    } if source_schedule is not None else set()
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

    if metax_ordinary and (needs_device_dptr or pipeline_schedule is not None):
        raise CodegenError('C550 ordinary codegen does not support device contexts or pipelines.')
    readonly_layout = (None if nvidia_readonly_plan is None else
                       dict(nvidia_readonly_plan.data["device_layout"]))
    if platform == "corex" and architecture == "bi_v150" and int(plan_launch["num_warps"]) == 16:
        from flagmega.codegen.triton.abi.corex_sme_abi import attach_flat_sme_calls
        attach_flat_sme_calls(encoded_calls, source_schedule)
        if specialize_readonly_layout:
            from flagmega.codegen.triton.layout.corex_readonly_layout import select_readonly_layouts
            readonly_layout = select_readonly_layouts(module, wrappers)
    if metax_ordinary:
        if specialize_readonly_layout:
            from flagmega.codegen.triton.layout.metax_readonly_layout import select_owner_major
            readonly_layout = select_owner_major(module, wrappers)
    amd_prefetch = add_next_invocation_qkv_prefetch(
        source_schedule["device_functions"] if source_schedule else (),
        encoded_calls,
        platform=platform,
        architecture=architecture,
    )
    if cooperative:
        amd_prefetch = add_split_k_weight_tile_prefetch(
            wrappers, mesh, platform=platform, architecture=architecture,
        ) or amd_prefetch
    if platform != "nvidia":
        for calls in encoded_calls.values():
            for call in calls:
                if call.get("arithmetic") == "chunk_bf16" or call.get("request_prefill") is not None:
                    raise CodegenError("KDA chunk_bf16 requires NVIDIA PTX fast math.")
                if call.get("family") == "rotary_embedding" and call.get("parameters", {}).get("bounded_accurate_trig"):
                    raise CodegenError("Bounded accurate rotary trigonometry requires NVIDIA PTX.")
                if any(call.get(key) for key in (
                    "iq4_xs_dp4a", "iq4_schedule", "q6_k_dp4a", "q6_k_dp4a_prequantized",
                    "q5_k_dp4a", "q5_k_dp4a_v2", "q5_k_dp4a_v3", "q5_k_dp4a_v4",
                )):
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
        call.get("norm_stats_reduction_algorithm") == "fma_1024"
        for calls in encoded_calls.values() for call in calls
    ):
        raise CodegenError("NormStats fma_1024 requires the NVIDIA SM90 target.")
    if (platform != "nvidia" or architecture != "sm90") and any(
        call.get("norm_stats_reduction_layout") == "contiguous_8"
        or call.get("norm_partial_reduction") == "global_tree"
        for calls in encoded_calls.values() for call in calls
    ):
        raise CodegenError("Contiguous NormStats/global-tree finalization requires the NVIDIA SM90 target.")
    if int(plan_launch["num_warps"]) < 2 and any(
        call.get("norm_stats_reduction_algorithm") == "fma_1024"
        for calls in encoded_calls.values() for call in calls
    ):
        raise CodegenError("NormStats fma_1024 requires at least two compute warps.")
    # A resumed raw TIR call also has to satisfy the approximation's target
    # contract; candidate filtering alone cannot protect this entry point.
    if any(not block_scaled_precision_supports_target(call.get("semantic_attrs", {}), platform, architecture)
           for calls in encoded_calls.values() for call in calls):
        raise CodegenError("SM90 reciprocal activation quantization requires the NVIDIA SM90 target.")
    raw_templates = package_plan.get("kernel_templates")
    if not isinstance(raw_templates, (tuple, list)):
        raise CodegenError("TIR package plan has no kernel-template closure.")
    specs = tuple(
        KernelTemplateSpec(
            str(value["kernel"]),
            str(value["variant"]),
            platform,
            architecture,
        )
        for value in raw_templates
    )
    registry = TritonTemplateRegistry()
    kernel_templates = tuple(registry.resolve(spec) for spec in specs)
    descriptor_specs = _merge_host_tensor_descriptor_specs(
        _host_tensor_descriptor_specs(package_plan, root_signature),
        tuple(generated_descriptor_specs),
        root_signature,
    )
    descriptor_names = [str(value["name"]) for value in descriptor_specs]
    offset_tables = source_schedule["function_offset_tables"] if source_schedule else []
    entry_signature = [field for name in root_signature
                       for field in (DEVICE_CONTEXT_ARGUMENTS if name == "device_dptr" else (name,))]
    signature = [*entry_signature, *descriptor_names, *(table["name"] for table in offset_tables)]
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
    if needs_device_dptr:
        scalar_arguments.update({name: "int64" for name in DEVICE_CONTEXT_HANDLES})
    typed_signature_arguments = [
        f"{name}: tl.constexpr" if needs_device_dptr and name == DEVICE_CONTEXT_MODE else name
        for name in signature
    ]
    typed_signature = ",\n    ".join(
        f"{name}: {emit_triton_scalar_type(scalar_arguments[name])}" if name in scalar_arguments else typed_name
        for name, typed_name in zip(signature, typed_signature_arguments, strict=True)
    )
    external_names = {
        str(value["name"]) for value in root_binding["arguments"]
    }
    descriptor_base = len(entry_signature)
    dynamic_descriptors = [
        descriptor_base + index
        for index, spec in enumerate(descriptor_specs)
        if str(spec["source"]) in external_names
    ]
    descriptor = {
        "schema": TIR_PACKAGE_DESCRIPTOR_SCHEMA,
        "symbol": str(launch["entry"]),
        "grid": [int(value) for value in plan_launch["grid"]],
        "num_warps": int(plan_launch["num_warps"]),
        "dynamic_argument_indices": list(
            range(len(root_binding["arguments"]))
        ) + dynamic_descriptors,
        "signature_arguments": [
            name for name in signature
        ],
        "pool_arguments": {str(pool["storage"]): str(pool["name"]) for pool in root_binding["pools"]},
        "typed_signature_arguments": typed_signature_arguments,
        "signature": typed_signature,
        "scalar_arguments": list(scalar_arguments),
        "host_tensor_descriptor_specs": plain_package_value(
            descriptor_specs
        ),
        "function_offset_tables": plain_package_value(offset_tables),
        "function_schedule": plain_package_value(root_schedule),
        # The logical context is not an external buffer or memory-pool root.
        # Only the generated entry expands it into two runtime scalar handles.
        "runtime_binding": plain_package_value({
            **root_binding,
            "signature": [
                name for name in root_binding["signature"]
                if name not in {"device_dptr", COUNTER_SLOT_ARGUMENT}
            ],
        }),
        "replicated_block_runtime_pool":
        replicated_block_runtime_pool,
        "render_calls":
        wrappers,
        **({'codegen_backend': codegen_backend, 'emit_logits': module.metadata['emit_logits']}
           if codegen_backend == 'triton-tle' else {}),
        **({'metax_decode_leaf_geometry': True} if module.metadata.get('metax_decode_leaf_geometry') is True else {}),
        **({'metax_readonly_soa': metax_soa} if metax_soa is not None else {}),
        "enable_metax_soa_byteperm": (codegen_backend == "triton-tle"
                                     and module.metadata.get("metax_iq4_byteperm") is True),
        "mtp_state_snapshots": bool(module.metadata.get("mtp_state_snapshots", False)),
        **({"triton_readonly_device_layout": readonly_layout} if readonly_layout is not None else {}),
        **({"triton_readonly_layout": finish_layout_data(nvidia_readonly_plan, plain_package_value(descriptor_specs))}
           if nvidia_readonly_plan is not None else {}),
        "entry_events": entry_events,
        "pipeline_schedule": pipeline_schedule,
        "device_functions": source_schedule["device_functions"] if source_schedule else [],
        "amd_prefetch": amd_prefetch,
        **({"counter_slots": counter_slots, "counter_slot_argument": COUNTER_SLOT_ARGUMENT}
           if counter_slots else {}),
        "amd_uniform_parameters": amd_uniform_parameters(platform, architecture),
        "use_tle": pipeline_schedule is not None or cooperative,
        "kernel_templates": kernel_templates,
        "kernel_template_specs": plain_package_value(raw_templates),
        "platform": platform,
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
    descriptor.update(describe_kernel_programs(module, package_plan, descriptor))
    if metax_ordinary:
        if codegen_backend == 'triton-tle':
            from flagmega.codegen.triton.renderers.quantized import ggml_decode_renderer
            ggml_decode_renderer.project_standalone_warps(descriptor, specialized_geometry=module.metadata.get('metax_decode_leaf_geometry') is True)
            project_lm_head = getattr(ggml_decode_renderer, 'project_q6_lm_head', None)
            if project_lm_head is not None:
                project_lm_head(module, descriptor)
            if module.metadata.get('metax_soa_panel16') is True:
                from flagmega.codegen.triton.layout.metax_readonly_layout import seal_panel16
                if metax_soa is None or not descriptor.get('programs'):
                    raise CodegenError('Panel16 requires outlined C550 SoA programs.')
                descriptor['metax_readonly_soa'] = seal_panel16(metax_soa, calls, descriptor['programs'])
            # Apply grid changes only after writer/reader layout closure.
            leaf_programs = {p['symbol']: p for p in descriptor.get('programs', ())}
            for launch in descriptor.get('kernels', ()):
                prog = leaf_programs[launch['entry_symbol']]
                readers = prog['render_calls']
                if len(readers) != 1:
                    continue
                c = readers[0]
                a = c.get('leaf', {})
                if (module.metadata.get('speculative_decode_phase') == 'round'
                        and module.metadata.get('speculative_draft_steps') == 2
                        and c.get('metax_persistent_head',{}).get('grid') == 832
                        and a.get('batch') in (1,3)):
                    c['metax_head_reduction_hoist'] = True
                if c.get('metax_hc_up_panel16') and c.get('metax_soa_panel16'):
                    launch['grid'] = [64,1,1]
                if (c.get('metax_qsa_hc_panel16_up') or c.get('metax_hc_q5_panel16_up') and c['call'] != 'n822') and c.get('metax_soa_panel16'):
                    launch.update(grid=[64, 1, 1], num_warps=8)
                    prog['num_warps'] = 8
                if module.metadata.get('metax_nextn_router_density') is True and not launch['call_path']:
                    if (c['call'] in ('n55', 'n126') and c['family'] == 'ggml_matvec_batch'
                            and (a.get('encoding'), a.get('n'), a.get('k'), a.get('batch')) == ('F32', 256, 2048, 1)
                            and launch['grid'] == [64, 1, 1]):
                        c['metax_nextn_dense_router'] = True
                        launch['grid'] = [256, 1, 1]
                if (module.metadata.get('metax_catchup_hc_up') is True and not launch['call_path']
                        and c['call'] == 'n822' and c['family'] == 'decode_hc_low_up_collapse_prepare_batch'
                        and launch['grid'] == [128, 1, 1] and launch['num_warps'] == 4
                        and a.get('tile') == 32 and a.get('encoding') == 'Q5_K'
                        and a.get('streams') == 4 and not a.get('emit_inject')
                        and set(a.get('modes', ())) == {'none', 'round_bf16'} and (not c.get('metax_soa_panel16') or c.get('metax_hc_q5_panel16_up'))):
                    c['metax_hc_up_dual'] = True
                    launch['grid'] = [512, 1, 1]
                    launch['num_stages'] = 1
                parts = module.metadata.get('metax_nextn_hc_norm_parts')
                if (parts in (2, 8) and type(parts) is int and not launch['call_path']
                        and c['call'] in ('n21', 'n42', 'n66', 'n92', 'n113', 'n137', 'n818')
                        and c['family'] in ('decode_hc_norm_prepare_batch', 'decode_hc_moe_norm_prepare_batch')
                        and a.get('rows') in (1, 2, 3)
                        and (a.get('streams'), a.get('hidden'), a.get('group'), a.get('epsilon')) == (4, 2048, 256, 1e-6)
                        and a.get('compact_q8k_elements') == 8192
                        and launch['grid'] == [a['rows'] * 4, 1, 1] and launch['num_warps'] == 4):
                    c['metax_nextn_hc_norm_parts'] = parts
                    launch['grid'] = [a['rows'] * 4, parts, 1]
                    launch['num_stages'] = 1
                if (c['family'] == 'decode_hc_norm_prepare_batch' and a.get('hc_norm_split_prepare')
                        and (a.get('rows'),a.get('streams'),a.get('hidden'),a.get('group'),a.get('epsilon')) == (3,4,2048,32,1e-6)):
                    c['metax_hc_split_norm_ready'] = True
                    launch['grid'] = [12,2,1]
                    launch['num_stages'] = 1
                if (c['family'] == 'decode_hc_moe_norm_prepare_batch'
                        and (a.get('rows'),a.get('streams'),a.get('hidden'),a.get('group'),a.get('epsilon')) == (3,4,2048,32,1e-6)
                        and a.get('compact_q8_elements') == 8192 and a.get('compact_q8_cuda_round')):
                    c['metax_hc_moe_norm_panel'] = True
                    launch['grid'] = [12,2,1]
                    launch['num_stages'] = 1
            if module.metadata.get('metax_independent_launches') is True:
                from .programs.structured_programs import project_independent_launches
                project_independent_launches(module, descriptor)
        if module.metadata.get('metax_nextn_projection_schedule') is True:
            from flagmega.codegen.triton.programs.metax_qsa_schedule import project_qsa
            project_qsa(descriptor)
            defs = {p['symbol']: p for p in descriptor['programs']}
            expected = {('n64', 'n63'): 1, ('n135', 'n134'): 2}
            hits = set()
            for launch in descriptor['kernels']:
                calls = tuple(launch['calls'])
                if calls not in expected:
                    continue
                p = defs[launch['entry_symbol']]
                if (launch['call_path'], launch['grid'], launch['num_warps'],
                    [c.get('metax_nextn_moe_pair') for c in p['render_calls']]) != ([], [640,1,1], 4, ['down','shared']):
                    raise CodegenError('NextN draft Down requires the reviewed disjoint Q5 pair')
                for call in p['render_calls']:
                    call['metax_nextn_projection_schedule_down'] = expected[calls]
                launch['num_stages'] = 2
                hits.add(calls)
            if hits != expected.keys():
                raise CodegenError('NextN draft Down missed either of its two expected pairs')
        if module.metadata.get('metax_nextn_projection_schedule_qsa_write') is True:
            hits = 0
            for launch in descriptor['kernels']:
                if launch['calls'] != ['n333']:
                    continue
                call, = defs[launch['entry_symbol']]['render_calls']
                leaf = call['leaf']; expected = {'rows':3,'tasks':22,'heads':16,'kv_heads':2,'index_heads':4,'width':256,'index_width':128,'capacity':512,'page_size':256,'rotary':64,'layers':10}
                if (launch['grid'],launch['num_warps'],call['family']) != ([67,1,1],4,'decode_qsa_qkv_rope_kv_batch') or not call['operands'].get('layer_scalar') or not leaf.get('qsa_rope_byteperm') or any(leaf.get(k)!=v for k,v in expected.items()):
                    raise CodegenError('QSA packed cache write requires ascending physical M3 verifier frames, paged KV, and exact packed projection ABI')
                call['metax_nextn_projection_schedule_qsa_write'] = True
                launch['grid'] = [123,1,1]
                launch['num_stages'] = 1
                hits += 1
            if hits != 10:
                raise CodegenError('QSA packed cache write expected ten QSA writer frames')
        if module.metadata.get('metax_catchup_schedule') is True:
            from flagmega.codegen.triton.programs.metax_catchup_schedule import project
            project(module, descriptor)
        if module.metadata.get('metax_nextn_eh_projection') is True:
            from flagmega.codegen.triton.programs.metax_nextn_eh_projection import project
            project(descriptor)
            if module.metadata.get('metax_nextn_attention') is True:
                from flagmega.codegen.triton.programs.metax_nextn_attention import project
                project(descriptor)
            if module.metadata.get('metax_nextn_hc_header') is True:
                from flagmega.codegen.triton.programs.metax_nextn_hc_header import project
                project(descriptor)
        if module.metadata.get('metax_head_schedule_head') is True:
            from flagmega.codegen.triton.programs.metax_head_schedule import project_heads
            project_heads(module, descriptor)
        from flagmega.codegen.triton.programs.metax_ordinary import validate_ordinary_descriptor
        validate_ordinary_descriptor(descriptor)
    if "persistent_window_resources" in module.metadata:
        from flagmega.ir.persistent_window import plan_window_resources

        descriptor["persistent_window_resources"] = plan_window_resources(
            module.metadata["persistent_window_resources"], root_binding["pools"],
            descriptor.get("kernels"), device_window_storage,
        )
    if 'metax_no_graph_regions' in module.metadata:
        from flagmega.codegen.triton.programs.metax_region_plan import FLAG, describe_regions
        if module.metadata[FLAG] is not True:
            raise CodegenError('C550 no-Graph region flag must be explicitly true.')
        descriptor[FLAG] = describe_regions(module, descriptor)
    return descriptor


def _host_tensor_descriptor_specs(
    package_plan: Mapping[str, object],
    root_signature: list[str],
) -> tuple[Mapping[str, object], ...]:
    raw = package_plan.get("host_tensor_descriptor_specs", ())
    if not isinstance(raw, (tuple, list)):
        raise CodegenError(
            "TIR package host_tensor_descriptor_specs must be a sequence."
        )
    specs = tuple(raw)
    if any(not isinstance(value, Mapping) for value in specs):
        raise CodegenError(
            "TIR package host tensor descriptor specs must be mappings."
        )
    names = tuple(str(value.get("name", "")) for value in specs)
    sources = tuple(str(value.get("source", "")) for value in specs)
    if (
        any(not value for value in (*names, *sources))
        or len(set(names)) != len(names)
        or set(names).intersection(root_signature)
    ):
        raise CodegenError(
            "TIR package host tensor descriptors require unique non-empty ABI "
            "names disjoint from pointer arguments."
        )
    unknown_sources = sorted(set(sources) - set(root_signature))
    if unknown_sources:
        raise CodegenError(
            "TIR package host tensor descriptors reference unknown roots: "
            f"{unknown_sources}."
        )
    return specs


def _merge_host_tensor_descriptor_specs(
    explicit: tuple[Mapping[str, object], ...],
    generated: tuple[Mapping[str, object], ...],
    root_signature: list[str],
) -> tuple[Mapping[str, object], ...]:
    specs = (*explicit, *generated)
    names = tuple(str(value.get("name", "")) for value in specs)
    sources = tuple(str(value.get("source", "")) for value in specs)
    if any(not value for value in (*names, *sources)):
        raise CodegenError(
            "TIR package host tensor descriptors require non-empty names and sources."
        )
    if len(set(names)) != len(names):
        duplicates = sorted({name for name in names if names.count(name) > 1})
        raise CodegenError(
            f"TIR package host tensor descriptor names are duplicated: {duplicates}."
        )
    conflicts = sorted(set(names).intersection(root_signature))
    if conflicts:
        raise CodegenError(
            "TIR package host tensor descriptor names conflict with pointer "
            f"arguments: {conflicts}."
        )
    unknown_sources = sorted(set(sources) - set(root_signature))
    if unknown_sources:
        raise CodegenError(
            "TIR package host tensor descriptors reference unknown roots: "
            f"{unknown_sources}."
        )
    return tuple(specs)


def _trip_scoped_stage_calls(source_schedule):
    """Return call ids of stages invoked once per counted-loop trip.

    The first set scales its pipe iteration by a statically known commit
    count; the second has to compute its own base at run time because the
    stream length is only known on the device.
    """

    found: set[str] = set()
    dynamic: set[str] = set()

    def walk(events):
        for event in events or ():
            if event.get("trip_scoped_pipe"):
                found.add(str(event.get("call")))
            if event.get("trip_scoped_dynamic"):
                dynamic.add(str(event.get("call")))
            if event.get("kind") == "loop":
                walk(event.get("events"))
    for role in ("consumer_events", "producer_events", "auxiliary_events"):
        walk(source_schedule.get(role))
    for definition in source_schedule.get("device_functions", ()) or ():
        schedule = definition.get("schedule") or {}
        for role in ("consumer_events", "producer_events", "auxiliary_events"):
            walk(schedule.get(role))
    return found, dynamic


def _attach_greedy_sample_workspace_slots(call):
    partials = {
        binding["formal"]: binding["buffers"][0]["abi"]
        for binding in call["workspaces"]
        if binding["formal"] in ("partial_max", "partial_index") and len(binding["buffers"]) == 1
    }
    if len(partials) != 2:
        return
    shape = tuple(partials["partial_max"]["local_capacity_shape"])
    if len(shape) != 2 or shape[0] != call["batch_capacity"]:
        return
    slots = shape[1]
    if all(tuple(abi["local_capacity_shape"]) == shape
           and abi.get("pool_scope_stride_bytes", 0) == 0
           and tuple(abi["scalar_storage_strides"]) == (slots, 1) for abi in partials.values()):
        call["partial_workspace_slots"] = slots


def _validate_metax_task_descriptor(descriptor):
    if (descriptor.get('platform'), descriptor.get('target_architecture')) == ('metax', 'c550'):
        from flagmega.codegen.triton.programs.metax_ordinary import validate_wide_task_descriptor

        validate_wide_task_descriptor(descriptor)


def prepare_tir_package(
    descriptor: dict[str, object], renderer_version: str
) -> dict[str, object]:
    """Render each namespace once for both the complete and split sources."""
    _validate_metax_task_descriptor(descriptor)
    if not descriptor.get("programs"):
        return descriptor
    context = {
        **descriptor,
        "renderer_version": renderer_version,
        "entry_template": "entrypoints/call_graph.py.jinja",
    }
    from flagmega.ir.metax_ticket_layout import GDN_CONV, HC_UP

    context.update(metax_gdn_conv_ticket=GDN_CONV.start, metax_hc_up_ticket=HC_UP.start)
    registry = TritonTemplateRegistry()
    mesh_contexts = any("mesh_context" in program for program in descriptor["programs"])
    programs = []
    for program in descriptor["programs"]:
        if program.get("entry_alias") or program.get("rendered_source"):
            programs.append(program)
            continue
        if mesh_contexts:
            local = {**context, **program, **program.get("mesh_context", {}), "programs": ()}
        else:
            # Match the explicit namespace bindings in programs.py.jinja.
            inherited = ("symbol", "num_warps", "entry_events", "render_calls", "device_functions",
                         "signature", "signature_arguments", "typed_signature_arguments",
                         "scalar_arguments", "device_context_abi")
            local = {**context, "programs": (),
                     **{name: program[name] if name in program else context[name] for name in inherited},
                     "pipeline_schedule": program.get("pipeline_schedule"),
                     "unspecialized_pointer_arguments": program.get("unspecialized_pointer_arguments", ()),
                     "scoped_entry_arguments": program.get("scoped_entry_arguments", ()),
                     "entry_inline_function": program.get("entry_inline_function"),
                     "tasks_per_owner": program.get("tasks_per_owner", 1)}
        if "metax_sparse_owner_projection" in program:
            local["metax_sparse_owner_projection"] = program["metax_sparse_owner_projection"]
        if 'metax_catchup_schedule_gate' in program:
            local['metax_catchup_schedule_gate'] = program['metax_catchup_schedule_gate']
        if 'metax_head_schedule_head_tail' in program:
            local['metax_head_schedule_head_tail'] = program['metax_head_schedule_head_tail']
        compact = program.get('metax_compact_ordinary_region')
        if compact is not None:
            local['metax_compact_ordinary_region'] = compact
        rendered = registry.render("module.py.jinja", local)
        events = program.get('entry_events', ())
        if events and 'cta_begin' in events[0]:
            from flagmega.codegen.triton.programs.cta_rebase import rebase_cta_sources
            rendered = rebase_cta_sources(rendered, events)
        if (descriptor.get("platform"), descriptor.get("target_architecture")) == ("metax", "c550"):
            from flagmega.codegen.triton.programs.metax_ordinary import validate_rendered_kernel_calls
            validate_rendered_kernel_calls(rendered, program.get("render_calls", ()), program_symbol=program["symbol"])
        programs.append({**program, "rendered_source": rendered})
    return {**descriptor, "programs": programs}


def render_tir_package(
    descriptor: dict[str, object], renderer_version: str
) -> str:
    _validate_metax_task_descriptor(descriptor)
    context = {
        **descriptor,
        "renderer_version": renderer_version,
        "entry_template": "entrypoints/call_graph.py.jinja",
    }
    programs = descriptor.get('programs', ())
    if programs:
        # Each outlined entry has its own complete template namespace and
        # schedule transformations. Assembling already rendered namespaces
        # must not run those transformations again on the package descriptor.
        if any(not p.get('rendered_source') and not p.get('entry_alias') for p in programs):
            context['programs'] = prepare_tir_package(descriptor, renderer_version)['programs']
        source = TritonTemplateRegistry().render("programs.py.jinja", context)
    else:
        source = TritonTemplateRegistry().render("module.py.jinja", context)
        # Non-outlined packages use the module namespace directly, so validate
        # their selected callables at the same finalized-source boundary.
        if (descriptor.get("platform"), descriptor.get("target_architecture")) == ("metax", "c550"):
            from flagmega.codegen.triton.programs.metax_ordinary import validate_rendered_kernel_calls
            validate_rendered_kernel_calls(source, descriptor.get('render_calls', ()),
                                           program_symbol=descriptor.get('symbol', '<module>'))
    if descriptor.get("amd_uniform_parameters"):
        source = add_uniform_parameter_prologue(source, skipped_symbols(descriptor.get("render_calls") or ()))
    if (descriptor.get("platform"), descriptor.get("target_architecture")) == ("metax", "c550"):
        from flagmega.codegen.triton.programs.metax_ordinary import validate_ordinary_source
        validate_ordinary_source(source, codegen_backend=descriptor.get('codegen_backend', 'triton'))
    return source


def _expand_entry_events(
    module: IRModule,
    function_name: str,
    bindings: Mapping[str, Mapping[str, object]],
    encoded_calls: Mapping[str, list[dict[str, object]]],
    actual_by_formal: Mapping[str, str],
    active: tuple[str, ...],
    storage_roots: Mapping[str, tuple[str, int]],
    descriptor_specs: list[Mapping[str, object]],
    call_path: tuple[str, ...],
) -> list[dict[str, object]]:
    if function_name in active:
        raise CodegenError(
            "Recursive TIR source schedule: "
            + " -> ".join((*active, function_name))
        )
    binding = bindings[function_name]
    call_by_id = {
        str(value["call"]): value for value in encoded_calls[function_name]
    }
    synchronization_before = memory_barriers_for_function(
        module, function_name
    )
    result: list[dict[str, object]] = []
    for event in _execution_events(module, function_name, binding):
        if event["kind"] == "kernel_call":
            call = call_by_id[str(event["call"])]
            result.append(_kernel_source_event(
                call,
                actual_by_formal,
                storage_roots,
                descriptor_specs,
                (*call_path, str(event["call"])),
                memory_dependencies=synchronization_before.get(
                    str(event["call"]), ()
                ),
            ))
            continue
        if event["kind"] != "function_call":
            raise CodegenError(
                f"TIR function @{function_name} has unknown event "
                f"{event['kind']!r}."
            )
        callee = str(event["callee"])
        if callee not in bindings:
            raise CodegenError(
                f"TIR function @{function_name} calls unplanned @{callee}."
            )
        local_actuals = emit_function_call_arguments(module, binding, event, callee_binding=bindings[callee])
        callee_signature = bindings[callee]["signature"]
        if len(local_actuals) != len(callee_signature):
            raise CodegenError(
                f"TIR call {event['call']!r} does not match @{callee} signature."
            )
        callee_actuals = {
            str(formal): _substitute(actual, actual_by_formal)
            for formal, actual in zip(
                callee_signature, local_actuals, strict=True
            )
        }
        callee_storage_roots = function_call_storage_roots(
            binding,
            bindings[callee],
            event,
            storage_roots,
        )
        nested = _expand_entry_events(
            module,
            callee,
            bindings,
            encoded_calls,
            callee_actuals,
            (*active, function_name),
            callee_storage_roots,
            descriptor_specs,
            (*call_path, str(event["call"])),
        )
        dependencies = synchronization_before.get(str(event["call"]), ())
        if nested and dependencies:
            nested[0]["memory_dependencies"] = plain_package_value((
                *tuple(nested[0].get("memory_dependencies", ())),
                *dependencies,
            ))
            scope, axes = _merge_barrier_requirements(
                (
                    str(nested[0].get("barrier_scope", "block")),
                    tuple(nested[0].get("barrier_axis_group_axes", ())),
                ) if nested[0].get("barrier_before") else None,
                _dependency_barrier_requirement(dependencies),
            )
            nested[0]["barrier_before"] = True
            nested[0]["barrier_scope"] = scope
            nested[0]["barrier_axis_group_axes"] = axes
        for value in nested:
            value["call"] = f"{event['call']}::{value['call']}"
        result.extend(nested)
    return result


def _kernel_source_event(
    call: Mapping[str, object],
    actual_by_formal: Mapping[str, str],
    storage_roots: Mapping[str, tuple[str, int]],
    descriptor_specs: list[Mapping[str, object]],
    call_path: tuple[str, ...],
    *,
    memory_dependencies,
) -> dict[str, object]:
    if "trace_layer_actual" in call:
        from .programs.trace_config import LAYER_ARGUMENT
        actual_by_formal = {
            **actual_by_formal,
            LAYER_ARGUMENT: _substitute(str(call["trace_layer_actual"]), actual_by_formal),
        }
    descriptor_arguments = _instantiate_descriptor_requests(
        call, storage_roots, descriptor_specs, call_path
    )
    descriptor_parameters = tuple(call.get("descriptor_parameters", ()))
    pointer_argument_count = len(call["arguments"]) - len(
        descriptor_parameters
    )
    pointer_arguments = call["arguments"][:pointer_argument_count]
    dependencies = tuple(memory_dependencies)
    requirement = _dependency_barrier_requirement(
        dependencies,
        force_full_grid=call["execution_kind"] == "collective",
    )
    barrier_scope, barrier_axis_group_axes = (
        (None, ()) if requirement is None else requirement
    )
    return {
        "kind": "tir.kernel_call",
        "call": str(call["call"]),
        "family": str(call["family"]),
        "variant": str(call["variant"]),
        "execution_kind": str(call["execution_kind"]),
        "participation_active": str(call.get("participation_active", "True")),
        "barrier_before": (
            call["execution_kind"] == "collective" or bool(dependencies)
        ),
        "barrier_scope": barrier_scope,
        "barrier_axis_group_axes": barrier_axis_group_axes,
        "memory_dependencies": plain_package_value(dependencies),
        "symbol": str(call["symbol"]),
        "pipeline_channels": call.get("pipeline_channels", ()),
        # How many pipe iterations one invocation consumes; a counted
        # loop needs it to advance the stage's iteration base per trip.
        "pipeline_commits_per_invocation": call.get(
            "pipeline_commits_per_invocation", 0
        ),
        "pipeline_consumer_workspaces": call.get(
            "pipeline_consumer_workspaces", ()
        ),
        "pipeline_consumer_parameters": call.get(
            "pipeline_consumer_parameters", ()
        ),
        "pipeline_producer_parameters": call.get(
            "pipeline_producer_parameters", ()
        ),
        "pipeline_auxiliary_consumer": call.get(
            "pipeline_auxiliary_consumer"
        ),
        **({"whole_head_core_operands": {
            name: _substitute(value, actual_by_formal)
            for name, value in call["whole_head_core_operands"].items()
        }} if "whole_head_core_operands" in call else {}),
        "arguments": ", ".join((
            *(
                _substitute(value, actual_by_formal)
                for value in pointer_arguments
            ),
            *descriptor_arguments,
        )),
    }


def _dependency_barrier_requirement(
    dependencies,
    *,
    force_full_grid: bool = False,
) -> tuple[str, tuple[int, ...]] | None:
    dependencies = tuple(dependencies)
    # A device dependency outranks the collective promotion below: a chip-local
    # grid barrier orders nothing between chips.
    if any(str(value.get("scope", "grid")) == "device" for value in dependencies):
        return "device", ()
    if force_full_grid:
        return "grid", ()
    if not dependencies:
        return None
    grid_axes = []
    for dependency in dependencies:
        if str(dependency.get("scope", "grid")) != "grid":
            continue
        axes = tuple(int(value) for value in dependency.get("axis_group_axes", ()))
        if not axes:
            return "grid", ()
        grid_axes.extend(axes)
    if grid_axes:
        return "grid", tuple(sorted(set(grid_axes)))
    return "block", ()


def _merge_barrier_requirements(
    lhs: tuple[str, tuple[int, ...]] | None,
    rhs: tuple[str, tuple[int, ...]] | None,
) -> tuple[str, tuple[int, ...]]:
    if lhs is None:
        assert rhs is not None
        return rhs
    if rhs is None:
        return lhs
    if "device" in {lhs[0], rhs[0]}:
        return "device", ()
    if lhs[0] == "block":
        return rhs
    if rhs[0] == "block":
        return lhs
    if not lhs[1] or not rhs[1]:
        return "grid", ()
    return "grid", tuple(sorted(set((*lhs[1], *rhs[1]))))


def _device_window_storage(
    wrappers: list[dict[str, object]],
    root_binding: Mapping[str, object],
) -> str | None:
    """Return the pool a kernel reads through peer chips, if any.

    Remote reads address the peer's instance at this pool's own offsets, so the
    registered FlagCX symmetric window has to be the pool allocation itself.
    One window exists per process, so two pools read remotely cannot both be
    registered.
    """

    storages = {
        str(leaf["remote_window_pool"])
        for call in wrappers
        for leaf in (call, *call.get("leaves", ()))
        if "remote_window_pool" in leaf
    }
    if not storages:
        return None
    if len(storages) > 1:
        raise CodegenError(
            "One FlagCX symmetric window exists per process, but cross-chip "
            f"reads span memory spaces {sorted(storages)}."
        )
    storage = storages.pop()
    pools = {str(pool["storage"]): pool for pool in root_binding["pools"]}
    pool = pools.get(storage)
    if pool is None:
        raise CodegenError(
            f"Cross-chip reads target memory space {storage!r}, which the entry "
            "runtime binding does not allocate as a pool."
        )
    if int(pool.get("scope_count", 1)) != 1:
        raise CodegenError(
            f"Cross-chip reads require a chip-scoped pool, but {storage!r} is "
            f"replicated per {pool.get('scope')}."
        )
    return storage


def _attach_grid_barrier_axis_groups(
    entry_events: list[dict[str, object]],
    pipeline_schedule: Mapping[str, object] | None,
    mesh: Mapping[str, object],
) -> tuple[dict[str, object], ...]:
    """Validate axis-group barriers, attach symbols, and deduplicate globals."""

    event_lists = [entry_events]
    if pipeline_schedule is not None:
        event_lists = [
            pipeline_schedule["consumer_events"],
            pipeline_schedule["producer_events"],
            pipeline_schedule["auxiliary_events"],
        ]
        event_lists.extend(
            definition["schedule"][role]
            for definition in pipeline_schedule["device_functions"]
            for role in ("consumer_events", "producer_events", "auxiliary_events")
        )
    physical_axes = tuple(
        int(value["placement_axis"])
        for value in mesh.get("mesh_axes", ())
        if str(value["level"]) == "b"
    )
    hierarchy = tuple(int(value) for value in mesh.get("mesh_hierarchy", ()))
    axis_names = tuple(str(value) for value in mesh.get("mesh_axis_names", ()))
    groups: dict[tuple[int, ...], dict[str, object]] = {}
    seen_events: set[int] = set()
    for events in event_lists:
        for event in events:
            # consumer_events is also entry_events for a pipeline package.
            if id(event) in seen_events:
                continue
            seen_events.add(id(event))
            axes = tuple(int(value) for value in (
                event.get("axis_group_axes", ())
                if event.get("kind") == "barrier"
                else event.get("barrier_axis_group_axes", ())
            ))
            if not axes:
                continue
            if tuple(sorted(set(axes))) != axes:
                raise CodegenError(
                    f"Grid barrier axis-group axes must be sorted and unique: {axes}."
                )
            unknown = tuple(axis for axis in axes if axis not in physical_axes)
            if unknown:
                raise CodegenError(
                    f"Grid barrier axes {unknown} are not physical block axes "
                    f"of the launch mesh {physical_axes}."
                )
            if axes == physical_axes:
                axes = ()
                if event.get("kind") == "barrier":
                    event["axis_group_axes"] = ()
                else:
                    event["barrier_axis_group_axes"] = ()
                continue
            shape = tuple(hierarchy[axis] for axis in axes)
            key = "_".join(
                f"{axis}x{extent}"
                for axis, extent in zip(axes, shape, strict=True)
            )
            event["barrier_axis_group_key"] = key
            groups[axes] = {
                "key": key,
                "axis_names_repr": repr(tuple(axis_names[axis] for axis in axes)),
                "shape_repr": repr(shape),
                "axes": axes,
                "shape": shape,
            }
    return tuple(groups[axes] for axes in sorted(groups))


def _instantiate_descriptor_requests(
    call: Mapping[str, object],
    storage_roots: Mapping[str, tuple[str, int]],
    descriptor_specs: list[Mapping[str, object]],
    call_path: tuple[str, ...],
) -> tuple[str, ...]:
    requests = call.get("host_tensor_descriptor_requests", ())
    if not isinstance(requests, (tuple, list)):
        raise CodegenError(
            "TIR call host tensor descriptor requests must be a sequence."
        )
    result: list[str] = []
    for request in requests:
        if not isinstance(request, Mapping):
            raise CodegenError(
                "TIR call host tensor descriptor request must be a mapping."
            )
        parameter = str(request.get("parameter", ""))
        local_source = str(request.get("source", ""))
        try:
            root_source, root_offset = storage_roots[local_source]
        except KeyError as error:
            raise CodegenError(
                f"TIR descriptor parameter {parameter!r} cannot resolve local "
                f"storage source {local_source!r} to an entry ABI root."
            ) from error
        kind = str(request.get("kind", ""))
        name = _descriptor_instance_name(call_path, parameter)
        expected = (
            {
                "parameter", "source", "kind", "offset_bytes", "dtype",
                "shape", "strides", "block_shape", "source_shape_axes", "padding",
            }
            if kind == "single"
            else {
                "parameter", "source", "kind", "dtype", "block_shape",
                "padding", "swizzle_mode", "entry_size_bytes", "entries",
            }
            if kind == "table"
            else None
        )
        if expected is None:
            raise CodegenError(
                f"Automatically generated descriptor {parameter!r} has "
                f"unsupported kind {kind!r}."
            )
        fields = set(request)
        if "rebase_axis" in fields:
            expected = expected | {"rebase_axis"}
        if kind == "single" and request.get("storage") == "device":
            expected = expected | {"storage", "box_shape", "swizzle_mode"}
        if fields != expected:
            raise CodegenError(
                f"TIR descriptor request {parameter!r} fields differ: "
                f"missing={sorted(expected - fields)}, "
                f"unexpected={sorted(fields - expected)}."
            )
        if kind == "single":
            spec = {
                key: value
                for key, value in request.items()
                if key not in {"parameter", "source", "offset_bytes", "rebase_axis"}
            }
            spec.update({
                "name": name,
                "source": root_source,
                "offset_bytes": root_offset + int(request["offset_bytes"]),
            })
        else:
            entries = request["entries"]
            if not isinstance(entries, (tuple, list)) or not entries:
                raise CodegenError(
                    f"TIR descriptor table {parameter!r} requires entries."
                )
            rebased_entries = []
            for index, entry in enumerate(entries):
                if not isinstance(entry, Mapping):
                    raise CodegenError(
                        f"TIR descriptor table {parameter!r} entry {index} "
                        "must be a mapping."
                    )
                entry_expected = {
                    "offset_bytes", "shape", "strides", "source_shape_axes",
                }
                entry_view_fields = {"source", "block_shape", "swizzle_mode"}
                if set(entry) not in (entry_expected, entry_expected | entry_view_fields):
                    raise CodegenError(
                        f"TIR descriptor table {parameter!r} entry {index} "
                        "fields differ."
                    )
                entry = dict(entry)
                entry_offset = root_offset
                if "source" in entry:
                    local_entry_source = entry["source"]
                    try:
                        entry["source"], entry_offset = storage_roots[local_entry_source]
                    except KeyError as error:
                        raise CodegenError(
                            f"Tensor-map table {parameter!r} cannot resolve "
                            f"entry source {local_entry_source!r}."
                        ) from error
                entry["offset_bytes"] = entry_offset + int(entry["offset_bytes"])
                rebased_entries.append(entry)
            spec = {
                key: value
                for key, value in request.items()
                if key not in {"parameter", "source", "entries", "rebase_axis"}
            }
            spec.update({
                "name": name,
                "source": root_source,
                "entries": tuple(rebased_entries),
            })
        if isinstance(descriptor_specs, DescriptorResources):
            result.extend(descriptor_specs.bind(spec, request.get("rebase_axis")))
            continue
        if "rebase_axis" in request:
            raise CodegenError("Rebased descriptor calls require a DescriptorResources ABI.")
        # Legacy callers without an origin ABI can still intern exact views.
        identical = next((value for value in descriptor_specs if {
            key: item for key, item in value.items() if key != "name"
        } == {key: item for key, item in spec.items() if key != "name"}), None)
        if identical is not None:
            result.append(str(identical["name"]))
            continue
        if any(str(value.get("name", "")) == name for value in descriptor_specs):
            raise CodegenError(
                f"Duplicate instantiated host tensor descriptor {name!r}."
            )
        descriptor_specs.append(spec)
        result.append(name)
    return tuple(result)


def _descriptor_instance_name(
    call_path: tuple[str, ...], parameter: str
) -> str:
    raw = "__".join((*call_path, parameter))
    stem = re.sub(r"[^a-zA-Z0-9_]+", "_", raw).strip("_").lower()
    if not stem:
        raise CodegenError("A host tensor descriptor requires a named call path.")
    if stem[0].isdigit():
        stem = f"call_{stem}"
    return f"_flagmega_{stem}_descriptor"


def _execution_events(module, function_name, binding):
    abi_events = binding["call_abi"]["events"]
    function = module.execution_function_map.get(function_name)
    if function is None:
        return tuple(abi_events)
    by_id = {str(value["call"]): value for value in abi_events}
    calls = execution_calls_of(function)
    if {call.call_id for call in calls} != set(by_id):
        raise CodegenError(
            f"ExecutionFunction @{function_name} call closure differs from its "
            "runtime binding ABI."
        )
    return tuple(by_id[call.call_id] for call in calls)


def _substitute(expression: str, values: Mapping[str, str]) -> str:
    if expression in values:
        return values[expression]
    names = tuple(sorted(values, key=len, reverse=True))
    if not names:
        return expression
    pattern = re.compile(
        r"(?<![A-Za-z0-9_])(" + "|".join(map(re.escape, names))
        + r")(?![A-Za-z0-9_])"
    )
    return pattern.sub(lambda match: f"({values[match.group(1)]})", expression)


def _verify_package_call_closure(
    package_plan: Mapping[str, object],
    bindings: Mapping[str, Mapping[str, object]],
) -> None:
    raw_calls = package_plan.get("calls")
    if not isinstance(raw_calls, (tuple, list)):
        raise CodegenError("TIR package plan has no selected call closure.")
    planned = _call_closure(raw_calls, source="target package plan")
    actual = _call_closure(
        (
            call
            for binding in bindings.values()
            for call in binding["call_abi"]["kernel_calls"]
        ),
        source="bufferized function graph",
    )
    if planned != actual:
        raise CodegenError(
            "Target TIR package call closure differs from the bufferized "
            f"function graph: planned={planned}, actual={actual}."
        )


def _call_closure(values, *, source: str) -> dict[str, tuple[str, str]]:
    """Return an order-independent implementation closure keyed by call id.

    A module stores functions in structural order while the runtime binding
    walks them in call-graph order.  Neither ordering is an execution schedule;
    execution order lives in each function ABI.  Requiring those two incidental
    orders to agree made otherwise identical multi-function packages fail.
    """

    result: dict[str, tuple[str, str]] = {}
    for value in values:
        call = str(value["call"])
        implementation = (str(value["family"]), str(value["variant"]))
        if call in result:
            raise CodegenError(
                f"Duplicate TIR call id {call!r} in {source}."
            )
        result[call] = implementation
    return result


def _local_mesh(value: object = None) -> dict[str, object]:
    if value is None:
        return {
            "grid_mesh": None,
            "mesh_hierarchy": (),
            "mesh_axis_names": (),
            "mesh_levels": (),
            "mesh_axes": (),
            "mesh_rank": 0,
            "mesh_size": 1,
            "mesh_axis_sources": (),
            "mesh_coordinate_strides": (),
            "mesh_device_extent": 1,
            "mesh_node_extent": 1,
            "mesh_requires_device_dptr": False,
            "mesh_topology_repr": "{}",
            "mesh_axes_repr": "[]",
        }
    topology = _mesh_context(value)
    return {
        **topology,
        "grid_mesh": None,
        # An ordinary launch executes one logical owner.  Retain placement
        # coordinates for generated address/writer expressions but do not turn
        # their logical topology into a multi-CTA launch.
        "mesh_size": 1,
    }


def _mesh_context(value: object) -> dict[str, object]:
    if not isinstance(value, Mapping):
        raise CodegenError(
            "Cooperative TIR codegen requires grid_mesh metadata."
        )
    hierarchy = tuple(int(item) for item in value.get("hierarchy", ()))
    names = str(value.get("name", ""))
    levels = str(value.get("hierarchy_levels", ""))
    if not hierarchy or len(names) != len(hierarchy) or len(levels) != len(hierarchy):
        raise CodegenError(
            "Triton distributed codegen requires a non-empty placement whose "
            "axis names and hierarchy levels match its rank."
        )
    if any(item <= 0 for item in hierarchy):
        raise CodegenError("Triton grid-mesh dimensions must be positive.")
    if any(level not in {"c", "d", "b"} for level in levels):
        raise CodegenError("Triton grid-mesh levels must be drawn from c/d/b.")
    if "b" not in levels:
        raise CodegenError("Triton distributed launch has no physical block axis.")
    # ``c``/``d`` coordinates identify a device/node rank through FlagCX;
    # only ``b`` coordinates are materialized by the per-rank Triton grid.
    # Keep placement rank/order for address arithmetic while exposing the
    # canonical TLE names for runtime shard queries.
    axis_names = tuple(
        "device" if level == "c" else
        "node" if level == "d" else
        f"block_{name}"
        for name, level in zip(names, levels, strict=True)
    )
    if len({name for name, level in zip(axis_names, levels, strict=True) if level == "b"}) != levels.count("b"):
        raise CodegenError("Triton physical grid-mesh axis names must be unique.")
    physical_names = tuple(
        axis_names[index]
        for index, level in enumerate(levels)
        if level == "b"
    )
    device_extent = prod(
        hierarchy[index] for index, level in enumerate(levels) if level == "c"
    )
    node_extent = prod(
        hierarchy[index] for index, level in enumerate(levels) if level == "d"
    )
    topology: dict[str, object] = {}
    if node_extent > 1:
        topology["node"] = node_extent
    if device_extent > 1:
        topology["device"] = device_extent
    topology["block"] = [
        (axis_names[index], hierarchy[index])
        for index, level in enumerate(levels)
        if level == "b"
    ]
    mesh_axis_sources = tuple(
        "device" if level == "c" and hierarchy[index] > 1 else
        "node" if level == "d" and hierarchy[index] > 1 else
        None
        for index, level in enumerate(levels)
    )
    mesh_coordinate_strides = tuple(
        prod(
            hierarchy[next_index]
            for next_index in range(index + 1, len(hierarchy))
            if mesh_axis_sources[next_index] == mesh_axis_sources[index]
        )
        if mesh_axis_sources[index] is not None else 1
        for index in range(len(hierarchy))
    )
    axes = tuple(
        {
            "placement_axis": index,
            "name": name,
            "size": hierarchy[index],
            "level": levels[index],
        }
        for index, name in enumerate(axis_names)
    )
    return {
        "grid_mesh": {
            "hierarchy": list(hierarchy),
            "name": names,
            "hierarchy_levels": levels,
        },
        "mesh_hierarchy": hierarchy,
        "mesh_axis_names": axis_names,
        "mesh_levels": tuple(levels),
        "mesh_axes": axes,
        "mesh_rank": len(hierarchy),
        "mesh_size": prod(hierarchy),
        "mesh_axis_sources": mesh_axis_sources,
        "mesh_coordinate_strides": mesh_coordinate_strides,
        "mesh_device_extent": device_extent,
        "mesh_node_extent": node_extent,
        "mesh_requires_device_dptr": device_extent > 1 or node_extent > 1,
        "mesh_topology_repr": repr(topology),
        "mesh_axes_repr": repr([
            (axis_names[index], hierarchy[index])
            for index, level in enumerate(levels)
            if level == "b"
        ]),
    }


def _shared_template_context(
    calls: list[dict[str, object]],
) -> dict[str, object]:
    matrix_calls = [
        call for call in calls
        if call["family"] in {"block_fp8", "matmul_glu"}
    ]
    recurrent = next(
        (call for call in calls if call["family"] == "gdn_recurrent"),
        {},
    )
    elementwise = next(
        (call for call in calls if call["family"] == "elementwise"),
        {},
    )
    return {
        "shared_silu": any(
            call["family"] in {"gdn_convolution", "gdn_recurrent", "matmul_glu"}
            for call in calls
        ),
        "tn": max(
            (int(call.get("tile_n", 128)) for call in matrix_calls),
            default=128,
        ),
        "recurrent_value_tile": int(recurrent.get("value_tile", 4)),
        "gdn_helper_variant": recurrent.get("variant", "persistent"),
        "head_block": int(recurrent.get("head_block", 128)),
        "projection_tile": int(recurrent.get("projection_tile", 128)),
        "query_scale_repr": str(recurrent.get("query_scale", "1.0")),
        "elementwise_block": int(elementwise.get("tile", 256)),
        "elementwise_packed_axes": False,
        "fastest_axis_order": (),
        "padded_shape": (),
        "logical_strides": (),
        "logical_shape": (),
        "prefetch_slots": __import__("flagmega.codegen.triton.programs.pipeline_geometry", fromlist=["PREFETCH_PROGRESS_SLOTS"]).PREFETCH_PROGRESS_SLOTS,
    }


__all__ = [
    "TIR_PACKAGE_DESCRIPTOR_SCHEMA",
    "describe_tir_package",
    "render_tir_package",
]
