# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Pluggable CallGraphExtension isolating MoE expert-bank runtime orchestration."""

from __future__ import annotations

import os
from collections.abc import Mapping
from contextlib import nullcontext
from math import prod
from threading import RLock

from flagmega.errors import ArtifactError, RuntimeContractError
from flagmega.ir import VectorType
from flagmega.runtime.core.lifecycle import RuntimeState
from flagmega.runtime.core.tensor_abi import _torch
from flagmega.runtime.hal import device_context, make_event, make_stream
from flagmega.runtime.offload import expert_bank as _expert_bank_module
from flagmega.runtime.offload.bank_capture import (
    bank_submission,
    enqueue_bank_eager,
    replay_bank_step_graph,
)
from flagmega.runtime.programs.extension import CallGraphExtension, register_call_graph_extension


def _structured_bank_external_writes(runtime):
    from flagmega.ir.bufferization.access_analysis import _node_accesses
    from flagmega.ir.bufferization.call_accesses import CallAccessResolver
    from flagmega.ir.core.graph_walk import function_nodes

    module, plan = runtime.ir_module, runtime.buffer_plan
    entry = module.function_map[module.entry]
    bindings = dict(plan.function_map[entry.name].values)
    resolver = CallAccessResolver(module, plan, _node_accesses)
    written = {
        access.physical_id
        for node in function_nodes(module, entry)
        if node.op in {"tir.call", "tir.kernel", "builtin.call", "control.for"}
        for access in resolver.accesses(entry.name, node, bindings)
        if access.mode != "read"
    }
    return frozenset(
        index
        for index, binding in enumerate(runtime.external_arguments)
        if str(plan.buffer_map[binding["buffer"]].physical_id) in written
    )


class ExpertBankRuntimeExtension(CallGraphExtension):
    """Own expert-bank binding checks, pool loading, stream scheduling, and graph replay."""

    name = "expert_bank"

    def __init__(self, runtime, expert_bank) -> None:
        from flagmega.abi.package.package_plan import plain_package_value
        from flagmega.abi.package.runtime_binding import describe_function_runtime_binding
        from flagmega.abi.programs.contracts import KERNEL_PROGRAM_STRUCTURED_SCHEMA

        bank_schemas = {"flagmega.kernel-programs/v4-functions", "flagmega.kernel-programs/v7-mesh-dag"}
        if expert_bank.nvfp4 is not None:
            bank_schemas = {KERNEL_PROGRAM_STRUCTURED_SCHEMA}
        binding_mismatch = (
            False
            if runtime._trust_verified or getattr(runtime.ir_module, "is_serve_artifact", False)
            else plain_package_value(describe_function_runtime_binding(runtime.ir_module))
            != plain_package_value(runtime.runtime_binding)
        )
        if (
            binding_mismatch
            or runtime.codegen.get("kernel_program_schema") not in bank_schemas
            or runtime.codegen.get("distributed_device_dptr")
            or runtime.codegen.get("device_window_storage") is not None
        ):
            raise ArtifactError("Expert bank requires its verified single-device function program ABI.")
        runtime._expert_bank = expert_bank
        runtime._bank_lock = RLock()
        runtime._bank_mapping = None
        runtime._bank_stream = None
        runtime._bank_native_graphs = runtime.manifest.get("target") == "nvidia-sm120"
        default_streams = "single" if runtime._bank_native_graphs else "all"
        runtime._bank_graph_streams = os.environ.get("FLAGMEGA_BANK_GRAPH_STREAMS", default_streams)
        if runtime._bank_graph_streams not in ("single", "gather", "all"):
            raise RuntimeContractError("FLAGMEGA_BANK_GRAPH_STREAMS must be single, gather, or all.")
        runtime._bank_gather_stream = None
        runtime._bank_gather_events = None
        runtime._bank_gather_schedule = ()
        runtime._bank_gather_input_ready = None
        runtime._bank_gather_input_publishers = frozenset()
        runtime._bank_shared_stream = None
        runtime._bank_shared_events = None
        runtime._bank_shared_schedule = ()
        runtime._bank_capture = None
        runtime._bank_external_writes = frozenset()
        runtime._bank_launch_specs = None

    def validate_load_options(self, runtime, *, workspace) -> None:
        if workspace is not None:
            raise RuntimeContractError("Expert bank execution requires a private workspace.")

    def is_managed_pool(self, pool: Mapping[str, object]) -> bool:
        return pool.get("expert_bank") is not None

    def wrap_load(self, runtime, load_fn, device, shared_rdata, workspace, workspace_pools, shared_state):
        with runtime._bank_lock:
            if runtime.runtime_state is not RuntimeState.CREATED:
                raise RuntimeContractError("Expert bank load requires a fresh runtime context.")
            specs = runtime._kernel_launch_specs()
            runtime._bank_launch_specs = specs
            runtime._bank_external_writes = (
                frozenset(int(index) for index in runtime.codegen["external_writes"])
                if "external_writes" in runtime.codegen
                else (
                    frozenset(index for spec in specs for index in spec["external_writes"])
                    if runtime._expert_bank.nvfp4 is None
                    else _structured_bank_external_writes(runtime)
                )
            )
            try:
                return load_fn(device, shared_rdata, workspace, workspace_pools, shared_state)
            except BaseException:
                runtime._release_resources()
                raise

    def load_pools(self, runtime, device, shared_state) -> dict[str, object]:
        shared_expert_bank = None if shared_state is None else shared_state.get("expert_bank")
        dynamic_cache = (
            any(
                spec.get("expert_cache_phase") == "plan" or spec.get("fork_gather")
                for spec in runtime.codegen.get("kernels", ())
            )
            or (
                bool(runtime.ir_module.metadata.get("tiered_banks"))
                and int(runtime.ir_module.metadata.get("nvfp4_dynamic_slots") or 0) > 0
            )
        )
        values = shared_expert_bank
        if values is None or not values:
            kv_reserve_bytes = 0
            paged_cfg = getattr(runtime, "_paged_config", None)
            index_cfg = getattr(runtime, "_index_config", None)
            if paged_cfg is not None and paged_cfg.max_sequence_length > 16384:
                caches = (paged_cfg,) if index_cfg is None else (paged_cfg, index_cfg)
                kv_reserve_bytes = sum(
                    -(-(prod(config.storage_shape) * config.cache_dtype.itemsize) // 256) * 256
                    for config in caches
                )
                # One VMM page of rounding slack per cache and for the resident tail.
                kv_reserve_bytes += (len(caches) + 1) * (2 << 20)
            extra_borrow = int(getattr(runtime, "_extra_borrow_bytes", 0) or 0)
            if extra_borrow > 0:
                kv_reserve_bytes += -(-extra_borrow // 256) * 256
            bank_kwargs = {
                "device": device,
                "dynamic_cache": dynamic_cache,
                "extra_resident_experts": runtime.ir_module.metadata.get("nvfp4_extra_resident_experts"),
                "dynamic_slots": runtime.ir_module.metadata.get("nvfp4_dynamic_slots"),
                "victim_layers": runtime.ir_module.metadata.get("nvfp4_cache_victims"),
                "kv_reserve_bytes": kv_reserve_bytes,
                "profile_path": os.environ.get("FLAGMEGA_EXPERT_PROFILE"),
                "verify_images": not runtime._trust_verified,
            }
            headroom_override = getattr(runtime, "_bank_headroom_bytes", None)
            if headroom_override is not None:
                bank_kwargs["headroom_bytes"] = int(headroom_override)
            values, runtime._bank_mapping = _expert_bank_module.load_expert_bank(
                runtime.artifact, runtime.manifest["expert_bank"], runtime._expert_bank, **bank_kwargs,
            )
            if shared_expert_bank is not None:
                shared_expert_bank.update(values)
        runtime._tail_borrow = values.get("_tail_borrow")
        runtime._resident_expert_count = values.get("_resident_expert_count")
        return {
            pool["name"]: values[pool["storage"]]
            for pool in runtime.runtime_binding["pools"]
            if pool.get("expert_bank") is not None
        }

    def prepare(self, runtime, external_arguments: tuple[object, ...]) -> None:
        with runtime._bank_lock:
            runtime._require_loaded()
            if runtime._prepared is not None:
                raise RuntimeContractError("Expert bank context is already prepared.")
            torch = _torch()
            with device_context(torch, runtime._device):
                # Keep caller-coordinated staged work ordered on the pinned stream when requested.
                stream = runtime._fixed_graph_stream if getattr(runtime, "_pin_graph_stream", False) else None
                if stream is None:
                    stream = make_stream(torch, runtime._device)
                runtime._prepare_backend(external_arguments)
                schedule = tuple(
                    (spec.get("stream_index", 0), spec.get("fork_gather", False), spec.get("join_gather", False))
                    for spec in runtime.codegen["kernels"]
                )
                if any(fork for _, fork, _ in schedule):
                    runtime._bank_gather_stream = make_stream(torch, runtime._device)
                    runtime._bank_gather_events = make_event(torch, runtime._device), make_event(torch, runtime._device)
                    runtime._bank_gather_schedule = schedule
                    runtime._bank_gather_input_publishers = frozenset(
                        index
                        for index, spec in enumerate(runtime.codegen["kernels"])
                        if spec.get("publish_gather_inputs")
                    )
                    if runtime._bank_gather_input_publishers:
                        runtime._bank_gather_input_ready = make_event(torch, runtime._device)
                shared = tuple(
                    (spec.get("fork_shared", False), spec.get("join_shared", False))
                    for spec in runtime.codegen["kernels"]
                )
                if any(fork for fork, _ in shared):
                    runtime._bank_shared_stream = make_stream(torch, runtime._device)
                    runtime._bank_shared_events = make_event(torch, runtime._device), make_event(torch, runtime._device)
                    runtime._bank_shared_schedule = shared
            runtime._bank_stream = stream

    def launch(self, runtime, external_arguments: tuple[object, ...], *, stream=None, capture_graph=True) -> None:
        with runtime._bank_lock:
            runtime._require_prepared()
            runtime._validate_external_arguments(external_arguments)
            with bank_submission(runtime, stream):
                if (
                    capture_graph
                    and runtime._step_graph_compatible
                    and replay_bank_step_graph(runtime, external_arguments)
                ):
                    return
                enqueue_bank_eager(runtime, external_arguments)

    def skip_validation_on_enqueue(self, runtime) -> bool:
        return True

    def validate_external_argument(self, runtime, index: int, descriptor: Mapping[str, object], value, spans) -> None:
        torch = _torch()
        buffer = runtime.buffer_plan.buffer_map[descriptor["buffer"]]
        dtype = buffer.dtype.elem_type if isinstance(buffer.dtype, VectorType) else buffer.dtype
        extent = buffer.physical_access_span.nbytes
        supplied = value.numel() * value.element_size()
        if runtime._runtime_dim_names:
            extent = min(extent, supplied)
        if value.dtype != getattr(torch, dtype.value) or supplied < extent:
            raise RuntimeContractError(
                f"Expert bank external buffer {buffer.id!r} has an invalid dtype or extent."
            )
        if extent:
            begin = value.data_ptr()
            spans.append((begin, begin + extent, index in runtime._bank_external_writes))

    def finalize_external_validation(self, runtime, spans) -> None:
        if not spans:
            return
        end = write_end = 0
        for begin, limit, writable in sorted(spans):
            if begin < write_end or (writable and begin < end):
                raise RuntimeContractError("Expert bank invocation has undeclared writable external aliases.")
            end = max(end, limit)
            if writable:
                write_end = limit

    def capture_guard(self, runtime):
        tail_borrow = getattr(runtime, "_tail_borrow", None)
        return nullcontext() if tail_borrow is None else tail_borrow.workspace_capture_guard()

    def graph_lock(self, runtime):
        return getattr(runtime, "_bank_lock", runtime._step_graph_lock)

    def sync_before_clear_graphs(self, runtime) -> bool:
        bank_stream = getattr(runtime, "_bank_stream", None)
        if bank_stream is None:
            return False
        bank_stream.synchronize()
        return True

    def close(self, runtime, close_fn, *, synchronize: bool = True):
        with runtime._bank_lock:
            # Mapped reads and captured pointers always retire before release.
            return close_fn(synchronize=False)

    def release(self, runtime) -> None:
        if runtime._device is not None:
            _torch().cuda.synchronize(runtime._device)
        if getattr(runtime, "_bank_capture", None) is not None:
            runtime._bank_capture._reset()
            runtime._bank_capture = None
        runtime._prepared = None
        runtime._bank_stream = None
        runtime._bank_gather_stream = None
        runtime._bank_gather_schedule = ()
        runtime._bank_gather_events = None
        runtime._bank_gather_input_ready = None
        runtime._bank_gather_input_publishers = frozenset()
        runtime._bank_shared_stream = None
        runtime._bank_shared_events = None
        runtime._bank_shared_schedule = ()
        runtime._bank_launch_specs = None
        tail_borrow = getattr(runtime, "_tail_borrow", None)
        if tail_borrow is not None:
            tail_borrow.close()
        # The restore worker reads pinned weight views until it stops.
        if getattr(runtime, "_bank_mapping", None) is not None:
            device = runtime._device
            if device is None:
                runtime._bank_mapping.close()
            else:
                with _torch().cuda.device(device):
                    runtime._bank_mapping.close()
            runtime._bank_mapping = None
        runtime._tail_borrow = None
        runtime._borrowed_cold_staging = None
        runtime._active_cold_staging = None
        runtime._expert_bank = None


def _build_expert_bank_extension(runtime) -> CallGraphExtension | None:
    if runtime.ir_module.metadata.get("expert_bank") is None:
        return None
    expert_bank = runtime.buffer_plan.expert_bank
    if expert_bank is None:
        return None
    return ExpertBankRuntimeExtension(runtime, expert_bank)


def _shared_expert_bank_state(manifest: Mapping[str, object]) -> tuple[str, object] | None:
    if "expert_bank" in manifest:
        return ("expert_bank", {})
    return None


def _validate_expert_bank_adapter(ir_module, manifest: Mapping[str, object], adapter) -> None:
    if ir_module is not None and ir_module.metadata.get("expert_bank") is not None and (
        not adapter.supports_specializations or manifest.get("expert_bank") is None
    ):
        raise ArtifactError("Expert bank requires a verified Triton artifact and its packed assets.")


def register_expert_bank_extension() -> None:
    from flagmega.runtime.entries.entry_selection import register_entry_suppressor

    register_call_graph_extension(
        _build_expert_bank_extension,
        shared_state_factory=_shared_expert_bank_state,
        adapter_validator=_validate_expert_bank_adapter,
    )
    register_entry_suppressor(lambda ir_module: ir_module.metadata.get("expert_bank") is not None)


__all__ = [
    "ExpertBankRuntimeExtension",
    "register_expert_bank_extension",
]
