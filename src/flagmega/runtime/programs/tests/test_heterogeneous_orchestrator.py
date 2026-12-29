# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Tests for HeterogeneousOrchestrator: two-phase MoE gather, multi-stream fallback, and strict checks."""

from __future__ import annotations

import ctypes

import pytest

from flagmega.errors import RuntimeContractError
from flagmega.ir.schemas.program_execution import (
    FunctionProgramExecution,
    GraphCaptureRegion,
    HostActionInvocation,
    ProgramExecution,
    ProgramInvocation,
    TransferInvocation,
)
from flagmega.runtime.hal.graph_builder import (
    GraphHostNodeSpec,
    GraphKernelNodeSpec,
    GraphMemcpyNodeSpec,
    validate_dependency_ids,
)
from flagmega.runtime.programs.orchestrator import BoundBufferView, HeterogeneousOrchestrator


class _RecordingExecutableGraph:
    def __init__(self, nodes):
        self.nodes = dict(nodes)
        self.launches: list[tuple[object, dict[str, int]]] = []
        self.updates: list[tuple[str, int, int, int, str]] = []
        self.closed = False

    @property
    def node_ids(self):
        return tuple(self.nodes)

    def launch(self, stream):
        snapshot = {
            nid: spec.src_ptr
            for nid, spec in self.nodes.items()
            if isinstance(spec, GraphMemcpyNodeSpec)
        }
        self.launches.append((stream, snapshot))

    def update_memcpy_node(self, node_id, *, dst_ptr, src_ptr, nbytes, copy_kind="h2d"):
        spec = self.nodes[node_id]
        self.nodes[node_id] = GraphMemcpyNodeSpec(
            node_id=node_id, dst_ptr=dst_ptr, src_ptr=src_ptr, nbytes=nbytes,
            copy_kind=copy_kind, depends_on=spec.depends_on,
        )
        self.updates.append((node_id, dst_ptr, src_ptr, nbytes, copy_kind))

    def close(self):
        self.closed = True


class _RecordingGraphBuilder:
    def __init__(self):
        self.nodes: dict[str, object] = {}
        self.closed = False

    def add_kernel_node(self, spec: GraphKernelNodeSpec):
        validate_dependency_ids(spec.node_id, spec.depends_on, self.nodes)
        self.nodes[spec.node_id] = spec

    def add_memcpy_node(self, spec: GraphMemcpyNodeSpec):
        validate_dependency_ids(spec.node_id, spec.depends_on, self.nodes)
        self.nodes[spec.node_id] = spec

    def add_host_node(self, spec: GraphHostNodeSpec):
        validate_dependency_ids(spec.node_id, spec.depends_on, self.nodes)
        self.nodes[spec.node_id] = spec

    def instantiate(self):
        return _RecordingExecutableGraph(self.nodes)

    def close(self):
        self.closed = True


class _GraphHal:
    def __init__(self):
        self.builders: list[_RecordingGraphBuilder] = []
        self.sync_count = 0

    def create_graph_builder(self, device=None):
        del device
        b = _RecordingGraphBuilder()
        self.builders.append(b)
        return b

    def synchronize_device(self, device):
        del device
        self.sync_count += 1


class _FakeEvent:
    def __init__(self, log: list[str], eid: int) -> None:
        self.log = log
        self.eid = eid

    def record(self, stream) -> None:
        self.log.append(f"record:e{self.eid}@s{stream.sid}")


class _FakeStream:
    def __init__(self, log: list[str], sid: int) -> None:
        self.log = log
        self.sid = sid

    def wait_event(self, ev: _FakeEvent) -> None:
        self.log.append(f"wait:s{self.sid}->e{ev.eid}")


class _EagerHal:
    def __init__(self):
        self.log: list[str] = []
        self.copies: list[tuple[str, int, int, int, int]] = []
        self._next_s = 1
        self._next_e = 1

    def create_graph_builder(self, device=None):
        del device
        return None

    def create_stream(self, device):
        del device
        st = _FakeStream(self.log, self._next_s)
        self._next_s += 1
        return st

    def create_event(self, *, enable_timing: bool = False):
        del enable_timing
        ev = _FakeEvent(self.log, self._next_e)
        self._next_e += 1
        return ev

    def synchronize_device(self, device):
        del device
        self.log.append("sync_device")

    def memcpy_h2d_async(self, dst, src, nbytes, stream):
        self.copies.append(("h2d", dst, src, nbytes, stream.sid))
        self.log.append(f"h2d@s{stream.sid}")


def _two_phase_moe_execution() -> ProgramExecution:
    pre_region = GraphCaptureRegion(
        name="main_graph_0",
        device_domain="gpu:0",
        capture_mode="explicit_graph",
        steps=(
            ProgramInvocation("router", device_domain="gpu:0", queue_kind="compute", stream_index=0),
        ),
    )
    resolve_step = HostActionInvocation(
        name="gather_experts__resolve_indices",
        action_kind="resolve_indirect_transfer",
        inputs=("expert_ids",),
        outputs=("gather_experts",),
        depends_on=("router",),
    )
    post_region = GraphCaptureRegion(
        name="main_graph_1",
        device_domain="gpu:0",
        capture_mode="explicit_graph",
        steps=(
            TransferInvocation(
                name="gather_experts",
                src_device_domain="host:0",
                dst_device_domain="gpu:0",
                src_buffer="cold_table",
                dst_buffer="gather_experts",
                nbytes=8192,
                indirect_indices_buffer="expert_ids",
                prefetch_depth=2,
                stream_index=1,
                depends_on=("gather_experts__resolve_indices",),
                transfer_kind="gather",
                copy_kind="h2d",
            ),
            ProgramInvocation(
                "shared_expert",
                device_domain="gpu:0",
                queue_kind="compute",
                stream_index=0,
                depends_on=("router",),
            ),
            ProgramInvocation(
                "routed_expert",
                device_domain="gpu:0",
                queue_kind="compute",
                stream_index=0,
                depends_on=("gather_experts", "shared_expert"),
            ),
        ),
    )
    return ProgramExecution(
        entry="main",
        functions=(FunctionProgramExecution("main", (pre_region, resolve_step, post_region)),),
    )


def test_two_phase_moe_gather_updates_source_before_downstream_graph_launch():
    hal = _GraphHal()
    buffers = {
        "cold_table": BoundBufferView(0x10000, 1 << 20, "host:0", is_host=True),
        "gather_experts": BoundBufferView(0x20000, 8192, "gpu:0", is_host=False),
    }
    active_expert = [3]

    def _resolve_host_action(step: HostActionInvocation):
        assert step.action_kind == "resolve_indirect_transfer"
        def _run(orchestrator: HeterogeneousOrchestrator) -> None:
            # Computes dynamic offset from routed expert id BEFORE main_graph_1 launches!
            src_addr = buffers["cold_table"].address + active_expert[0] * 8192
            orchestrator.update_indirect_transfer("gather_experts", src_ptr=src_addr)
        return _run

    orch = HeterogeneousOrchestrator(
        _two_phase_moe_execution(),
        hal=hal,
        device="cuda:0",
        buffers=buffers,
        kernel_resolver=lambda step: GraphKernelNodeSpec(
            node_id=step.symbol,
            function_handle=0x100,
            grid=(4, 1, 1),
            block=(128, 1, 1),
            # Deliberately omit depends_on here to verify orchestrator enforces DAG + lane edges!
        ),
        host_action_resolver=_resolve_host_action,
    )

    # First run: active_expert=3 -> main_graph_1 launches with src_ptr = 0x10000 + 3*8192 ON THIS INVOCATION!
    orch.run(stream=0xABC)
    assert hal.sync_count == 1  # synchronized after pre_region before reading indices on host!
    post_graph = orch._compiled_regions["main_graph_1"]
    assert post_graph.nodes["routed_expert"].depends_on == ("gather_experts", "shared_expert")
    assert post_graph.launches[0] == (0xABC, {"gather_experts": 0x10000 + 3 * 8192})

    # Second run with changed routing index=7 -> updated in place, zero graph rebuild!
    active_expert[0] = 7
    orch.run(stream=0xABC)
    assert len(hal.builders) == 2  # pre + post built once, never rebuilt
    assert post_graph.launches[1] == (0xABC, {"gather_experts": 0x10000 + 7 * 8192})
    orch.close()
    assert post_graph.closed


def test_orchestrator_eager_multistream_events_sync_and_h2h_copy():
    hal = _EagerHal()
    src_arr = (ctypes.c_uint8 * 16)(*range(16))
    dst_arr = (ctypes.c_uint8 * 16)()
    buffers = {
        "cold_table": BoundBufferView(0x10000, 1 << 20, "host:0", is_host=True),
        "gather_experts": BoundBufferView(0x20000, 8192, "gpu:0", is_host=False),
        "h_src": BoundBufferView(ctypes.addressof(src_arr), 16, "host:0", is_host=True),
        "h_dst": BoundBufferView(ctypes.addressof(dst_arr), 16, "host:0", is_host=True),
    }
    launched: list[str] = []
    orch = HeterogeneousOrchestrator(
        _two_phase_moe_execution(),
        hal=hal,
        device="cpu",
        buffers=buffers,
        kernel_resolver=lambda step: (lambda st, s=step.symbol: launched.append(f"{s}@s{st.sid}")),
        host_action_resolver=lambda _step: (lambda _o: hal.log.append("host_resolve")),
    )
    orch.run(stream=_FakeStream(hal.log, 0))
    assert len(launched) == 3
    # Verify host_resolve ran AFTER sync_device!
    assert hal.log.index("sync_device") < hal.log.index("host_resolve")
    # Verify H2D copy ran on its own copy stream and routed_expert waited on it!
    assert any(entry.startswith("wait:") for entry in hal.log)

    # Also verify h2h transfer copies bytes via memmove in eager mode.
    h2h_exec = ProgramExecution(
        entry="main",
        functions=(FunctionProgramExecution("main", (
            TransferInvocation("h2h_op", "host:0", "host:0", "h_src", "h_dst", nbytes=16, copy_kind="h2h"),
        )),),
    )
    HeterogeneousOrchestrator(
        h2h_exec, hal=hal, device="cpu", buffers=buffers, kernel_resolver=lambda _s: (lambda _st: None),
    ).run(stream=_FakeStream(hal.log, 0))
    assert list(dst_arr) == list(range(16))


def test_orchestrator_range_domain_validation_and_abandoned_builder_cleanup():
    hal = _GraphHal()
    bad_buffers = {
        "cold_table": BoundBufferView(0x10000, 1024, "host:0", is_host=True),  # smaller than 8192!
        "gather_experts": BoundBufferView(0x20000, 8192, "gpu:0", is_host=False),
    }
    orch = HeterogeneousOrchestrator(
        _two_phase_moe_execution(),
        hal=hal,
        device="cuda:0",
        buffers=bad_buffers,
        kernel_resolver=lambda step: GraphKernelNodeSpec(
            node_id=step.symbol, function_handle=0x100, grid=(1, 1, 1), block=(32, 1, 1),
        ),
    )
    with pytest.raises(RuntimeContractError, match="out of range"):
        orch.prepare()
    # The failed post_region builder was deterministically closed and leaked no _transfer_records!
    assert hal.builders[-1].closed is True
    assert orch._transfer_records == {}
    orch.close()
