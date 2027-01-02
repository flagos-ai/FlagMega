# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Render a bufferized TIR call graph as a C++ FTT source package."""

from __future__ import annotations

import hashlib
import os
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path

from flagmega.abi.native.config import CppCodegenConfig
from flagmega.abi.native.program_abi import (
    CPP_PACKAGE_DESCRIPTOR_SCHEMA,
    CPP_RENDERER_VERSION,
    runtime_dimension_formal,
)
from flagmega.abi.package.package_descriptor import describe_execution_package
from flagmega.abi.package.runtime_binding import runtime_dimension_arguments
from flagmega.compiler.core.codegen.cpp.bindings import (
    _argument_types,
    _mark_int8_weights,
    _reject_unsupported_constructs,
)
from flagmega.compiler.core.codegen.cpp.launch import (
    _barrier_group_bases,
    _cpp_block_threads,
    _cpp_launch_fields,
    _grid_barrier_counter_slots,
    _grid_total_blocks,
)
from flagmega.compiler.core.codegen.cpp.layout.packed import _gemv_k_streams
from flagmega.compiler.core.codegen.cpp.layout.packed import _weight_block as _weight_block
from flagmega.compiler.core.codegen.cpp.layout.packed import _weight_group_stride as _weight_group_stride
from flagmega.compiler.core.codegen.cpp.layout.packed import _weight_k_lane as _weight_k_lane
from flagmega.compiler.core.codegen.cpp.layout.sme import (
    _apply_sme_call_hints,
    _mark_shared_exit_barriers,
    _select_attention_staging,
    _sme_arena_elems,
)
from flagmega.compiler.core.codegen.cpp.platforms.amd import amd_compute_capability, configure_amd_entry
from flagmega.compiler.core.codegen.cpp.platforms.hexagon.chunk_projection import (
    attach_hexagon_rdata_chunks as attach_hexagon_rdata_chunks,
)
from flagmega.compiler.core.codegen.cpp.platforms.hexagon.launch import require_vector_kernels
from flagmega.compiler.core.codegen.cpp.template_data.context import annotate_quantized_dot
from flagmega.compiler.core.codegen.cpp.templates import CppKernelTemplateSpec, CppTemplateRegistry
from flagmega.compiler.core.codegen.cpp.worker import (
    _attention_capture_diagnostic,
    _mark_contiguous_norm_sources,
    _validate_cpu_worker_entry,
)
from flagmega.compiler.core.codegen.cpp.worker import _cpu_diagnostic_pools as _cpu_diagnostic_pools
from flagmega.compiler.core.codegen.host_policy import CPU_EXECUTION_POLICY, CPU_WORKER_EXECUTION_POLICY
from flagmega.compiler.core.codegen.source_package import default_source_services, project_source_package
from flagmega.compiler.core.diagnostics import Dumper
from flagmega.contracts.codegen import resolve_capability_snapshot
from flagmega.errors import CodegenError
from flagmega.ir import IRModule, verify_buffer_plan, verify_module


def _template_isa(snapshot: Mapping[str, object] | None) -> tuple[str | None, str | None]:
    if not isinstance(snapshot, Mapping):
        return None, None
    raw_family = snapshot.get("isa_family")
    raw_profile = snapshot.get("isa_profile")
    isa_family = str(raw_family) if isinstance(raw_family, str) and raw_family else None
    isa_profile = str(raw_profile) if isinstance(raw_profile, str) and raw_profile else None
    if isa_family is None:
        return None, None
    return isa_family, isa_profile


def _capability_snapshot_for(
    module: IRModule, architecture: str, capability_snapshot: Mapping[str, object] | None,
) -> Mapping[str, object] | None:
    snapshot = capability_snapshot or module.metadata.get("target_capability")
    if isinstance(snapshot, Mapping):
        return snapshot
    return resolve_capability_snapshot(architecture) if architecture else None


def describe_cpp_package(
    module: IRModule, *, config: CppCodegenConfig | None = None,
    capability_snapshot: Mapping[str, object] | None = None,
) -> dict[str, object]:
    """Extend the shared TIR descriptor with the C++ package's own facts."""
    if module.heterogeneous_plans or module.heterogeneous_programs:
        raise CodegenError("Generic codegen cannot emit heterogeneous TIR.", stage=module.stage)


    # The C++ device-function ABI passes one pointer per buffer and types every
    # formal from the ABI of the kernel call that binds it. The pooled calling
    # convention instead folds provable buffer formals into a pool base plus a
    # displacement read from a generated offset table, which leaves those
    # formals with no binding to be typed from and adds a table argument that
    # is not a buffer at all. Ask the shared descriptor for the unpooled
    # convention rather than teaching every template to undo it.
    active = CppCodegenConfig.from_env_or_defaults() if config is None else config
    abi = describe_execution_package(module, pool_function_arguments=False)
    if abi.target_platform == "spacemit" and abi.target_architecture == "k3":
        from flagmega.compiler.core.codegen.cpp.platforms.spacemit.k3.package import describe

        return describe(module, abi, active)
    registry = CppTemplateRegistry()

    worker_policy = (
        abi.target_platform == "cpu"
        and module.metadata.get("execution_policy") == CPU_WORKER_EXECUTION_POLICY
    )

    def resolve_templates(specs, platform, architecture):
        isa_family, isa_profile = (
            (None, None)
            if worker_policy
            else _template_isa(_capability_snapshot_for(module, architecture, capability_snapshot))
        )
        templates = (
            CppKernelTemplateSpec(
                str(spec["kernel"]), str(spec["variant"]), platform, architecture,
                isa_family=isa_family, isa_profile=isa_profile,
            )
            for spec in specs
        )
        return tuple(registry.resolve(spec) if registry.available(spec) else None for spec in templates)

    descriptor = project_source_package(
        module, abi, services=default_source_services(), resolve_templates=resolve_templates,
        descriptor_schema=CPP_PACKAGE_DESCRIPTOR_SCHEMA, pool_function_arguments=False,
    )
    descriptor["cpp_codegen_config"] = asdict(active)
    worker_execution = (
        descriptor.get("platform") == "cpu"
        and module.metadata.get("execution_policy") == CPU_WORKER_EXECUTION_POLICY
    )
    if worker_execution and descriptor.get("programs"):
        raise CodegenError(
            "cpu-worker/v1 does not support native program packages.",
            stage=module.stage,
        )
    if 'counter_epoch_plan' in module.metadata and (
            not descriptor.get('programs') or descriptor.get('platform') != 'nvidia'):
        raise CodegenError('Counter epoch plans require a serial NVIDIA program package.', stage=module.stage)
    if descriptor.get("programs"):
        from .programs import describe_cpp_programs

        return describe_cpp_programs(
            module,
            descriptor,
            lambda m, d: _describe_cpp_entry(m, d, config=active, capability_snapshot=capability_snapshot),
        )
    binding = descriptor["runtime_binding"]
    if dimensions := runtime_dimension_arguments(binding):
        descriptor["native_runtime_dimensions"] = [
            runtime_dimension_formal(name, binding["dim_bounds"][symbol]) for symbol, name in dimensions.items()
        ]
    return _describe_cpp_entry(module, descriptor, config=active, capability_snapshot=capability_snapshot)


def _resolve_cpp_templates(registry, specs, worker_execution, stage):
    if worker_execution:
        resolved_templates = tuple(registry.resolve(spec) for spec in specs)
        missing = tuple(
            f"{spec.kernel}/{spec.variant}"
            for spec, template in zip(specs, resolved_templates, strict=True)
            if "/platforms/cpu_worker/" not in template
        )
    else:
        missing = tuple(
            f"{spec.kernel}/{spec.variant}"
            for spec in specs
            if not registry.available(spec)
        )
    if missing:
        implementation = "worker template" if worker_execution else "template"
        raise CodegenError(
            f"The C++ backend has no {implementation} for kernel(s) "
            f"{list(missing)}. Add them under {registry.root}, or compile this "
            "model with the Triton backend.",
            stage=stage,
        )
    if not worker_execution:
        resolved_templates = tuple(registry.resolve(spec) for spec in specs)
    return resolved_templates


def _describe_cpp_entry(module, descriptor, *, config: CppCodegenConfig, capability_snapshot=None):
    # Template annotations belong to this entry; the verified call schedule
    # can also supply other program projections.
    descriptor = {**descriptor, "render_calls": [dict(call) for call in descriptor.get("render_calls", ())]}
    platform = str(descriptor.get("platform", ""))
    architecture = str(descriptor.get("target_architecture", ""))
    registry = CppTemplateRegistry()
    execution_policy = (
        module.metadata.get("execution_policy", CPU_EXECUTION_POLICY)
        if platform == "cpu" else CPU_EXECUTION_POLICY
    )
    if platform == "cpu" and execution_policy not in {
        CPU_EXECUTION_POLICY, CPU_WORKER_EXECUTION_POLICY
    }:
        raise CodegenError(
            f"Unsupported CPU execution policy {execution_policy!r}.",
            stage=module.stage,
        )
    worker_execution = execution_policy == CPU_WORKER_EXECUTION_POLICY and platform == "cpu"
    worker_count = int(module.metadata.get("worker_count", 0))
    if worker_execution:
        _validate_cpu_worker_entry(descriptor, module.stage)
    snapshot = _capability_snapshot_for(module, architecture, capability_snapshot)
    isa_family, isa_profile = (None, None) if worker_execution else _template_isa(snapshot)
    specs = tuple(
        CppKernelTemplateSpec(
            str(value["kernel"]),
            str(value["variant"]),
            "cpu_worker" if worker_execution else (platform or None),
            architecture or None,
            isa_family=isa_family,
            isa_profile=isa_profile,
        )
        for value in descriptor.get("kernel_template_specs", ())
    )
    resolved_templates = _resolve_cpp_templates(registry, specs, worker_execution, module.stage)
    attention_diagnostic = _attention_capture_diagnostic(
        descriptor, platform=platform, worker_execution=worker_execution, stage=module.stage)
    _reject_unsupported_constructs(descriptor, module)
    weight_quantization = _mark_int8_weights(descriptor, module, worker_execution)
    if descriptor.get("distributed_entry") and tuple(descriptor["grid"][1:]) != (1, 1):
        raise CodegenError("C++ distributed mesh addressing requires a one-dimensional physical launch grid.")
    if platform == "hexagon" and os.environ.get("FLAGMEGA_HEXAGON_REQUIRE_KERNELS") == "1":
        require_vector_kernels(descriptor.get("render_calls", ()), module.stage)
    # Derive the per-call GEMV knobs first: the arena size below reads the
    # weight group stride this fills in.
    _gemv_k_streams(descriptor)
    if platform == "cpu" and worker_execution:
        _mark_contiguous_norm_sources(descriptor)
    # The flat SME ISA and FIFO count waits are an ivcore11 capability.
    from types import SimpleNamespace

    if snapshot is None:
        raise CodegenError(f"No registered C++ capability for {architecture!r}.")
    capability = SimpleNamespace(**snapshot)
    block_threads = (
        int(capability.warp_size) if worker_execution
        else _cpp_block_threads(descriptor, capability, config)
    )
    warp_size = int(capability.warp_size)
    if worker_execution and "cpp_codegen_config" in descriptor:
        # cpu-worker/v1 forces one warp per block; record the effective width so
        # the artifact's typed-plan check reads it instead of the SIMT formula.
        descriptor["cpp_codegen_config"]["block_threads"] = block_threads
    if platform == "nvidia" and warp_size != 32:
        raise CodegenError("NVIDIA FTT requires the target's physical 32-lane warp contract.")
    use_sme = (
        config.use_sme and not worker_execution
        and getattr(capability, "supports_flat_sme_count_wait", False)
    )
    if use_sme:
        from flagmega.compiler.core.codegen.cpp.layout.readonly import select_readonly_layouts

        descriptor.update(block_threads=block_threads, warp_size=warp_size,
                          sme_slots=config.sme_slots, sme_pad=config.sme_pad)
        descriptor["readonly_device_layout"] = select_readonly_layouts(module, descriptor)
        _apply_sme_call_hints(descriptor, block_threads, warp_size, config)
        # A schedule barrier immediately after the call drains every CTA's
        # partial readers before any following call can reuse shared storage.
        # Standalone calls and schedules without that proof retain the exit
        # rendezvous in the fused template.
        _mark_shared_exit_barriers(descriptor)
    descriptor.update({
        "schema": CPP_PACKAGE_DESCRIPTOR_SCHEMA,
        "kernel_templates": resolved_templates,
        "entry_template": (
            "entrypoints/cpu_worker_call_graph.cpp.jinja" if worker_execution
            else "entrypoints/call_graph.cpp.jinja"
        ),
        **({
            "execution_policy": execution_policy,
            "worker_count": worker_count,
            "weight_quantization": weight_quantization,
        } if platform == "cpu" else {}),
        "block_threads": block_threads,
        "tiled_depth": config.tiled_depth,
        # Warp geometry is a target property, not an FTT constant: the
        # reductions fold inside a warp before touching shared memory, so the
        # slot count follows the target's warp size. Taken from the registered
        # target's capability rather than hardcoded, so a target with a
        # different warp width renders correctly instead of silently
        # mis-sizing the buffers.
        "warp_size": warp_size,
        "warps": block_threads // warp_size,
        **_cpp_launch_fields(descriptor, platform, worker_execution),
        "launch_resource_limits": {
            "max_threads_per_block": capability.max_threads_per_block,
            "max_shared_memory_bytes": capability.max_shared_memory_bytes,
            "max_registers_per_sm": capability.max_registers_per_sm,
            "compute_capability": (amd_compute_capability(architecture) if platform == "amd"
                                   else list(getattr(capability, "compute_capability", (7, 1)))),
        },
        "sme": use_sme,
        "sme_slots": config.sme_slots,
        "sme_pad": config.sme_pad,
        "qkv_tiled": config.qkv_tiled,
        "qkv_hoist": config.qkv_hoist,
        "qkv_pair": config.qkv_pair,
        "run_load": "load_run_narrow" if config.narrow_loads else "load_run",
        "sme_arena_elems": _sme_arena_elems(
            descriptor, block_threads // warp_size, config=config),
        "grid_total_blocks": _grid_total_blocks(descriptor),
        "grid_barrier_counter_slots": _grid_barrier_counter_slots(descriptor),
        "grid_barrier_group_bases": _barrier_group_bases(descriptor),
        "argument_types": _argument_types(descriptor, module),
        "cpu_diagnostic_pools": (
            _cpu_diagnostic_pools(descriptor) if platform == "cpu" else {}
        ),
        "cpu_attention_diagnostic": attention_diagnostic,
    })
    if platform == "amd":
        configure_amd_entry(descriptor)
    if platform == "espressif":
        from flagmega.compiler.core.codegen.cpp.platforms.espressif.esp32p4.package import (
            RUNNER_TEMPLATE,
            runner_layout,
        )

        descriptor["launch_resource_limits"].pop("compute_capability")
        descriptor.update(entry_template=RUNNER_TEMPLATE, launch_admission="single-hart/v1",
                          native_runner=runner_layout(module, descriptor))
    from flagmega.compiler.core.codegen.gdn_head_gates import validate_call as validate_head_gates
    for call in descriptor.get("render_calls", ()):
        validate_head_gates(call, descriptor)
        annotate_quantized_dot(call)
    if use_sme and descriptor["sme_arena_elems"]:
        descriptor["shared_arena_reuse"] = True
        _select_attention_staging(descriptor, capability)
        shared_floats = max((
            int(call.get("cpp_attention_shared_bytes", 0)) // 4
            or (2 * int(call.get("token_tile", 0)) + 4 + block_threads)
            for call in descriptor["render_calls"] if call["family"] == "paged_attention_partial"), default=0)
        if any(call["family"] == "greedy_sample" for call in descriptor["render_calls"]):
            shared_floats = max(shared_floats, 3 * block_threads)
        descriptor["sme_arena_elems"] = max(descriptor["sme_arena_elems"], 2 * shared_floats)
        if descriptor["sme_arena_elems"] * 2 > capability.max_shared_memory_bytes:
            raise CodegenError("C++ shared arena exceeds the target per-block memory budget.")
    if not use_sme:
        descriptor["sme_arena_elems"] = 0
    return descriptor


def render_hexagon_chunked_source(
    module: IRModule,
    chunks: Sequence[tuple[int, int]],
    *,
    emit_table: bool = True,
    report_chunks: bool = False,
    config: CppCodegenConfig | None = None,
    capability_snapshot: Mapping[str, object] | None = None,
) -> str:
    """Render a Hexagon C++ source package natively with chunked rdata addressing."""
    verify_module(module, expected_stage="bufferized_tir", expected_dialect="bufferized_tir")
    verify_buffer_plan(module)
    descriptor = describe_cpp_package(module, config=config, capability_snapshot=capability_snapshot)
    chunked = attach_hexagon_rdata_chunks(
        descriptor, chunks, emit_table=emit_table, report_chunks=report_chunks,
    )
    return render_cpp_package(chunked, CPP_RENDERER_VERSION)


def render_cpp_package(
    descriptor: Mapping[str, object], renderer_version: str
) -> str:
    if descriptor.get("platform") == "spacemit":
        return CppTemplateRegistry().render(descriptor["entry_template"], descriptor)
    if descriptor.get("cpp_programs"):
        from .programs import render_program_package
        return render_program_package(descriptor, renderer_version)
    context = {**descriptor, "renderer_version": renderer_version}
    return CppTemplateRegistry().render("module.cpp.jinja", context)


def render_cpp_source_package(
    module: IRModule,
    output_dir: str | Path,
    *,
    dumper: Dumper | None = None,
    cpp_operator_profile: str | None = None,
    config: CppCodegenConfig | None = None,
    capability_snapshot: Mapping[str, object] | None = None,
) -> dict[str, object]:
    """Write one generated ``generated_kernels.cpp`` and describe it."""

    verify_module(
        module,
        expected_stage="bufferized_tir",
        expected_dialect="bufferized_tir",
    )
    verify_buffer_plan(module)
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    descriptor = describe_cpp_package(module, config=config, capability_snapshot=capability_snapshot)
    if cpp_operator_profile is not None:
        if runtime_dimension_arguments(descriptor["runtime_binding"]):
            raise CodegenError("C++ operator profiling requires fixed runtime shapes.")
        from flagmega.compiler.core.codegen.cpp.operator_profile import configure_descriptor
        descriptor = configure_descriptor(descriptor, cpp_operator_profile)
    source = render_cpp_package(descriptor, CPP_RENDERER_VERSION)
    source_path = destination / "generated_kernels.cpp"
    source_path.write_text(source, encoding="utf-8", newline="\n")
    package = {
        "renderer": CPP_RENDERER_VERSION,
        "renderer_spec": "bufferized-tir-cpp",
        "kind": "tir_call_graph_cpp/v1",
        "source": source_path.name,
        "source_sha256": hashlib.sha256(source.encode("utf-8")).hexdigest(),
        "symbol": descriptor["symbol"],
        "grid": descriptor["grid"],
        "block_threads": descriptor["block_threads"],
        "dynamic_argument_indices": descriptor.get(
            "dynamic_argument_indices", ()
        ),
        **{
            key: value
            for key, value in descriptor.items()
            if key not in {
                "symbol",
                "grid",
                "kernel_templates",
                "kernel_template_specs",
                "render_calls",
                "entry_events",
                "entry_template",
                "block_threads",
            }
        },
    }
    if dumper is not None:
        from flagmega.compiler.core.codegen.package_diagnostics import (
            dump_codegen,
            dump_schedules,
        )

        dump_schedules(module, dumper)
        dump_codegen(module, package, source, dumper)
    from flagmega.abi.package.launch_attestation import DIGEST_FIELD, launch_identity

    package[DIGEST_FIELD] = launch_identity(package, module.semantic_hash)
    return package
