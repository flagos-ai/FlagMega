# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Hardware-agnostic heterogeneous execution orchestrator for ProgramExecution."""

from __future__ import annotations

import ctypes
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from typing import Any

from flagmega.errors import RuntimeContractError
from flagmega.ir.schemas.program_execution import (
    GraphCaptureRegion,
    HostActionInvocation,
    ProgramExecution,
    ProgramInvocation,
    TransferInvocation,
    verify_execution_dag,
)
from flagmega.runtime.hal.graph_builder import (
    ExecutableDeviceGraph,
    GraphCopyKind,
    GraphHostNodeSpec,
    GraphKernelNodeSpec,
    GraphMemcpyNodeSpec,
)


@dataclass(frozen=True)
class BoundBufferView:
    """Resolved physical pointer, byte capacity, and domain ownership for one buffer."""

    address: int
    nbytes: int
    device_domain: str
    is_host: bool = False


@dataclass(frozen=True)
class _BoundTransferRecord:
    region_name: str
    dst_buffer: str
    copy_kind: GraphCopyKind
    original_nbytes: int
    dst_capacity: int


def _resolve_copy_kind(step: TransferInvocation, src: BoundBufferView, dst: BoundBufferView) -> GraphCopyKind:
    if step.copy_kind is not None:
        return step.copy_kind  # type: ignore[return-value]
    if src.is_host and not dst.is_host:
        return "h2d"
    if not src.is_host and dst.is_host:
        return "d2h"
    if src.is_host and dst.is_host:
        return "h2h"
    return "d2d"


def _step_id(step: Any) -> str:
    return step.symbol if isinstance(step, ProgramInvocation) else step.name


def _lane_key(step: Any) -> tuple[str, str, int] | None:
    if isinstance(step, ProgramInvocation):
        return (step.device_domain or "default", step.queue_kind or "compute", step.stream_index or 0)
    if isinstance(step, TransferInvocation):
        return (step.dst_device_domain, "copy", step.stream_index)
    return None


class HeterogeneousOrchestrator:
    """Execute a verified ``ProgramExecution`` via explicit device graphs or multi-stream HAL."""

    def __init__(
        self,
        execution: ProgramExecution,
        *,
        hal: Any,
        device: Any,
        buffers: Mapping[str, BoundBufferView],
        kernel_resolver: Callable[[ProgramInvocation], GraphKernelNodeSpec | Callable[[Any], None]],
        host_action_resolver: Callable[[HostActionInvocation], Callable[[Any], None]] | None = None,
    ) -> None:
        verify_execution_dag(execution)
        self._execution = execution
        self._hal = hal
        self._device = device
        self._buffers = dict(buffers)
        self._kernel_resolver = kernel_resolver
        self._host_action_resolver = host_action_resolver
        self._compiled_regions: dict[str, ExecutableDeviceGraph] = {}
        self._transfer_records: dict[str, _BoundTransferRecord] = {}

    def _validate_transfer_buffers(
        self, step: TransferInvocation,
    ) -> tuple[BoundBufferView, BoundBufferView, int, GraphCopyKind]:
        if step.src_buffer not in self._buffers or step.dst_buffer not in self._buffers:
            raise RuntimeContractError(
                f"Transfer {step.name!r} requires bound src={step.src_buffer!r} and dst={step.dst_buffer!r}."
            )
        src_buf = self._buffers[step.src_buffer]
        dst_buf = self._buffers[step.dst_buffer]
        if src_buf.device_domain != step.src_device_domain:
            raise RuntimeContractError(
                f"Transfer {step.name!r} src buffer {step.src_buffer!r} is on {src_buf.device_domain!r}, "
                f"expected {step.src_device_domain!r}."
            )
        if dst_buf.device_domain != step.dst_device_domain:
            raise RuntimeContractError(
                f"Transfer {step.name!r} dst buffer {step.dst_buffer!r} is on {dst_buf.device_domain!r}, "
                f"expected {step.dst_device_domain!r}."
            )
        nbytes = dst_buf.nbytes if step.nbytes is None else step.nbytes
        if nbytes <= 0 or nbytes > src_buf.nbytes or nbytes > dst_buf.nbytes:
            raise RuntimeContractError(
                f"Transfer {step.name!r} nbytes={nbytes} out of range for "
                f"src({src_buf.nbytes}) / dst({dst_buf.nbytes})."
            )
        return src_buf, dst_buf, nbytes, _resolve_copy_kind(step, src_buf, dst_buf)

    def _build_region_graph(self, region: GraphCaptureRegion) -> ExecutableDeviceGraph | None:
        if region.capture_mode != "explicit_graph":
            return None
        create_builder = getattr(self._hal, "create_graph_builder", None)
        if not callable(create_builder):
            return None
        builder = create_builder(self._device)
        if builder is None:
            return None

        pending_transfers: dict[str, _BoundTransferRecord] = {}
        region_ids: set[str] = set()
        last_on_lane: dict[tuple[str, str, int], str] = {}
        instantiated: ExecutableDeviceGraph | None = None
        try:
            for step in region.steps:
                sid = _step_id(step)
                lane = _lane_key(step)
                deps = [d for d in step.depends_on if d in region_ids]
                if lane is not None and lane in last_on_lane and last_on_lane[lane] not in deps:
                    deps.append(last_on_lane[lane])
                dep_tuple = tuple(deps)

                if isinstance(step, ProgramInvocation):
                    resolved = self._kernel_resolver(step)
                    if not isinstance(resolved, GraphKernelNodeSpec):
                        return None
                    merged = tuple(dict.fromkeys((*dep_tuple, *(d for d in resolved.depends_on if d in region_ids))))
                    builder.add_kernel_node(replace(resolved, node_id=sid, depends_on=merged))
                elif isinstance(step, TransferInvocation):
                    src_buf, dst_buf, nbytes, kind = self._validate_transfer_buffers(step)
                    builder.add_memcpy_node(
                        GraphMemcpyNodeSpec(
                            node_id=sid,
                            dst_ptr=dst_buf.address,
                            src_ptr=src_buf.address,
                            nbytes=nbytes,
                            copy_kind=kind,
                            depends_on=dep_tuple,
                        )
                    )
                    pending_transfers[sid] = _BoundTransferRecord(
                        region_name=region.name,
                        dst_buffer=step.dst_buffer,
                        copy_kind=kind,
                        original_nbytes=nbytes,
                        dst_capacity=dst_buf.nbytes,
                    )
                elif isinstance(step, HostActionInvocation):
                    callback = (
                        (lambda _data: None)
                        if self._host_action_resolver is None
                        else self._host_action_resolver(step)
                    )
                    builder.add_host_node(
                        GraphHostNodeSpec(node_id=sid, callback=callback, user_data=step, depends_on=dep_tuple)
                    )
                region_ids.add(sid)
                if lane is not None:
                    last_on_lane[lane] = sid

            instantiated = builder.instantiate()
        finally:
            if instantiated is None:
                close_fn = getattr(builder, "close", None)
                if callable(close_fn):
                    close_fn()

        self._transfer_records.update(pending_transfers)
        return instantiated

    def _sync_before_host(self, streams: Mapping[object, Any], caller_stream: Any) -> None:
        sync_fn = getattr(self._hal, "synchronize_device", None)
        if callable(sync_fn):
            sync_fn(self._device)
            return
        for st in (*streams.values(), caller_stream):
            s_sync = getattr(st, "synchronize", None)
            if callable(s_sync):
                s_sync()

    def _dispatch_eager_step(self, step: Any, target_stream: Any, streams, caller_stream: Any) -> None:
        if isinstance(step, ProgramInvocation):
            resolved = self._kernel_resolver(step)
            if callable(resolved):
                resolved(target_stream)
                return
            raise RuntimeContractError(f"Eager fallback for program {step.symbol!r} requires a callable launcher.")
        if isinstance(step, TransferInvocation):
            src_buf, dst_buf, nbytes, kind = self._validate_transfer_buffers(step)
            if kind == "h2d":
                self._hal.memcpy_h2d_async(dst_buf.address, src_buf.address, nbytes, target_stream)
            elif kind == "d2h":
                self._hal.memcpy_d2h_async(dst_buf.address, src_buf.address, nbytes, target_stream)
            elif kind == "d2d":
                self._hal.memcpy_d2d_async(dst_buf.address, src_buf.address, nbytes, target_stream)
            elif kind == "h2h":
                self._sync_before_host(streams, caller_stream)
                ctypes.memmove(dst_buf.address, src_buf.address, nbytes)
            else:
                raise RuntimeContractError(f"Unsupported copy_kind {kind!r} for transfer {step.name!r}.")
            return
        raise RuntimeContractError(f"Unsupported orchestrator step {type(step).__name__}.")

    def _run_eager_sequence(self, steps: tuple[Any, ...], caller_stream: Any) -> None:
        streams: dict[tuple[str, str, int], Any] = {}
        events: dict[str, Any] = {}
        create_stream = getattr(self._hal, "create_stream", None)
        create_event = getattr(self._hal, "create_event", None)

        def _stream_for(step: Any) -> Any:
            lane = _lane_key(step)
            if lane is None or not callable(create_stream):
                return caller_stream
            if lane not in streams:
                st = create_stream(self._device)
                streams[lane] = caller_stream if st is None else st
            return streams[lane]

        for step in steps:
            sid = _step_id(step)
            if isinstance(step, HostActionInvocation):
                self._sync_before_host(streams, caller_stream)
                if self._host_action_resolver is not None:
                    self._host_action_resolver(step)(self)
                continue
            target_stream = _stream_for(step)
            wait_stream = getattr(target_stream, "wait_event", None)
            if callable(wait_stream):
                for dep in step.depends_on:
                    ev = events.get(dep)
                    if ev is not None:
                        wait_stream(ev)
            self._dispatch_eager_step(step, target_stream, streams, caller_stream)
            if callable(create_event) and target_stream is not None:
                ev = create_event(enable_timing=False)
                if ev is not None and callable(getattr(ev, "record", None)):
                    ev.record(target_stream)
                    events[sid] = ev

        caller_wait = getattr(caller_stream, "wait_event", None)
        if callable(caller_wait):
            for ev in events.values():
                caller_wait(ev)

    def prepare(self) -> None:
        """Build explicit device graphs for all eligible ``GraphCaptureRegion`` entries."""
        fn = next(f for f in self._execution.functions if f.function == self._execution.entry)
        for step in fn.steps:
            if isinstance(step, GraphCaptureRegion) and step.name not in self._compiled_regions:
                graph = self._build_region_graph(step)
                if graph is not None:
                    self._compiled_regions[step.name] = graph

    def update_indirect_transfer(
        self,
        transfer_name: str,
        *,
        src_ptr: int,
        dst_ptr: int | None = None,
        nbytes: int | None = None,
    ) -> None:
        """Update a dynamic ``mem.gather`` / MoE offload memcpy node in place before launch."""
        record = self._transfer_records.get(transfer_name)
        if record is None:
            raise RuntimeContractError(f"Transfer {transfer_name!r} is not bound to an explicit device graph.")
        dst_buf = self._buffers[record.dst_buffer]
        resolved_bytes = record.original_nbytes if nbytes is None else nbytes
        if resolved_bytes <= 0 or resolved_bytes > record.dst_capacity:
            raise RuntimeContractError(
                f"Updated transfer {transfer_name!r} nbytes={resolved_bytes} exceeds "
                f"dst capacity {record.dst_capacity}."
            )
        graph = self._compiled_regions[record.region_name]
        graph.update_memcpy_node(
            transfer_name,
            dst_ptr=dst_buf.address if dst_ptr is None else dst_ptr,
            src_ptr=src_ptr,
            nbytes=resolved_bytes,
            copy_kind=record.copy_kind,
        )

    def run(self, *, stream: Any = None) -> None:
        """Launch all steps of the entry ``ProgramExecution`` in topological order."""
        self.prepare()
        fn = next(f for f in self._execution.functions if f.function == self._execution.entry)
        pending_device_work = False
        for step in fn.steps:
            if isinstance(step, GraphCaptureRegion):
                compiled = self._compiled_regions.get(step.name)
                if compiled is not None:
                    compiled.launch(stream)
                else:
                    self._run_eager_sequence(step.steps, stream)
                pending_device_work = True
            elif isinstance(step, HostActionInvocation):
                if pending_device_work:
                    self._sync_before_host({}, stream)
                    pending_device_work = False
                if self._host_action_resolver is not None:
                    self._host_action_resolver(step)(self)
            else:
                self._run_eager_sequence((step,), stream)
                pending_device_work = True

    def close(self) -> None:
        for graph in self._compiled_regions.values():
            graph.close()
        self._compiled_regions.clear()
        self._transfer_records.clear()


__all__ = ["BoundBufferView", "HeterogeneousOrchestrator"]
