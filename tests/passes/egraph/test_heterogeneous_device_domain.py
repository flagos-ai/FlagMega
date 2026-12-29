# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""End-to-end tests for device_domain IR types, mem.copy/gather/scatter, heterogeneous E-graph scheduling, and transfer planning."""

from __future__ import annotations

from dataclasses import replace

import pytest

from flagmega import ir
from flagmega.compiler.core.passes.core.plan_transfers import (
    TRANSFER_PLAN_KEY,
    StagingSlotContract,
    plan_heterogeneous_execution,
    plan_transfers,
)
from flagmega.compiler.core.passes.tir.bufferize.plan_builder import BufferizationOptions, plan_buffers
from flagmega.compiler.core.rewrite.egraph import (
    EGraphRewriter,
    NodeScheduleCost,
    ScheduleHardwareBudget,
    default_topology_schedule_cost,
    queue_kind_for_op,
)
from flagmega.errors import IRSchemaError, IRVerificationError
from flagmega.ir import F
from flagmega.ir.bufferization import (
    AllocationStrategy,
    MemoryAllocationScope,
    MemorySharingScope,
    MemorySpace,
)
from flagmega.ir.schemas.heterogeneous_topology import (
    DeviceEndpoint,
    HeterogeneousTopology,
    InterconnectLink,
)
from flagmega.ir.schemas.program_execution import (
    FunctionProgramExecution,
    GraphCaptureRegion,
    HostActionInvocation,
    ProgramExecution,
    ProgramInvocation,
    TransferInvocation,
    invocation_from_data,
    verify_execution_dag,
)
from flagmega.ir.schemas.program_order import (
    STREAM_SCHEDULE_KEY,
    NodeStreamBinding,
    QueueKind,
    StreamSchedule,
    assign_streams_by_intervals,
    module_stream_schedule,
)
from flagmega.ir.types.distributed_type import SBP, Placement


def _host_gpu_topology() -> HeterogeneousTopology:
    return HeterogeneousTopology(
        devices=(
            DeviceEndpoint(
                "gpu:0", "nvidia-sm120", compute_units=128, bandwidth_capacity=100,
                copy_engines=1, collective_engines=1, cross_stream_sync_us=1.0, domain_kind="device",
            ),
            DeviceEndpoint(
                "host:0", "cpu-x86_64", compute_units=32, bandwidth_capacity=100,
                copy_engines=1, collective_engines=1, cross_stream_sync_us=0.5, domain_kind="host",
            ),
        ),
        links=(
            InterconnectLink("host:0", "gpu:0", bandwidth_gbps=50.0, latency_us=2.0, engines=1),
            InterconnectLink("gpu:0", "host:0", bandwidth_gbps=50.0, latency_us=2.0, engines=1),
        ),
    )


def test_device_domain_types_mem_transfer_ops_and_strict_verification(tmp_path):
    class HetGraph(ir.Module):
        def __init__(self) -> None:
            super().__init__(dialect="high_level", stage="imported", entry="main")

        def forward(self) -> None:
            cold_table = self.input(
                "cold_table",
                ir.quantized_tensor_type("float16", (64, 16, 16), "q4_0", device_domain="host:0"),
                id="cold_table",
            )
            dense_table = self.input(
                "dense_table",
                ir.tensor_type("float16", (64, 16, 16), device_domain="host:0"),
                id="dense_table",
            )
            indices = self.input("indices", ir.tensor_type("int32", (1, 4), device_domain="gpu:0"), id="indices")
            x = self.input("x", ir.tensor_type("float16", (1, 4, 16, 16), device_domain="gpu:0"), id="x")
            q_staged = F.mem.gather(cold_table, indices, "gpu:0", axis=0, prefetch_depth=2, name="q_staged")
            d_staged = F.mem.gather(dense_table, indices, "gpu:0", axis=0, prefetch_depth=2, name="d_staged")
            y = F.math.add(x, d_staged, name="y")
            out = F.mem.copy(y, "host:0", name="out")
            updated_table = F.mem.scatter(dense_table, indices, y, axis=0, name="updated_table")
            self.function("main", [cold_table, dense_table, indices, x], [q_staged, out, updated_table])

    mod = ir.verify_module(HetGraph().build())
    assert ir.type_device_domain(mod.node_map["q_staged"].type) == "gpu:0"
    assert ir.type_device_domain(mod.node_map["y"].type) == "gpu:0"
    assert ir.type_device_domain(mod.node_map["out"].type) == "host:0"
    assert ir.type_device_domain(mod.node_map["updated_table"].type) == "host:0"

    # Verify quantized gather byte calculation and scatter preserving values as src_buffer!
    planned = plan_transfers(mod)
    exec_plan = ProgramExecution.from_data(planned.metadata[TRANSFER_PLAN_KEY]["execution"])
    all_transfers = {}
    for step in exec_plan.functions[0].steps:
        if isinstance(step, GraphCaptureRegion):
            for inner in step.steps:
                if isinstance(inner, TransferInvocation):
                    all_transfers[inner.name] = inner
        elif isinstance(step, TransferInvocation):
            all_transfers[step.name] = step
    assert all_transfers["q_staged"].nbytes > 0
    assert all_transfers["updated_table"].transfer_kind == "scatter"
    assert all_transfers["updated_table"].src_buffer == "y"
    assert all_transfers["updated_table"].dst_buffer == "dense_table"

    script = ir.script_source(mod)
    assert "@host:0" in script and "@gpu:0" in script

    checkpoint = tmp_path / "het.py"
    ir.emit_module(mod, checkpoint)
    reloaded = ir.load_module(checkpoint)
    assert reloaded.semantic_hash == mod.semantic_hash

    # Rejects mixed device_domains on ordinary ops.
    class BadCrossDomain(ir.Module):
        def __init__(self) -> None:
            super().__init__(dialect="high_level", stage="imported", entry="main")

        def forward(self) -> None:
            a = self.input("a", ir.tensor_type("float32", (1, 16), device_domain="host:0"), id="a")
            b = self.input("b", ir.tensor_type("float32", (1, 16), device_domain="gpu:0"), id="b")
            self.function("main", [a, b], [F.math.add(a, b, name="bad")])

    with pytest.raises(IRSchemaError, match="cannot mix operands across device domains"):
        BadCrossDomain().build()

    # Rejects tir.buffer_view relabeling host bytes as gpu bytes!
    b = ir.IRBuilder(dialect="lowered_tir", stage="lowered_tir")
    t_h = ir.tensor_type("float32", (1, 16), device_domain="host:0")
    t_g = ir.tensor_type("float32", (1, 16), device_domain="gpu:0")
    v = b.var("v", t_h, id="v")
    bad_view = b.call("tir.buffer_view", (v,), t_g, id="bad_view", attrs={"alias_kind": "reshape"})
    b.function("main", (v,), (bad_view,))
    with pytest.raises(IRVerificationError, match="cannot change device_domain"):
        ir.verify_module(b.build(entry="main"))

    # Rejects tir.kernel mixing host and gpu operands for an ordinary op!
    b2 = ir.IRBuilder(dialect="lowered_tir", stage="lowered_tir")
    vh = b2.var("vh", t_h, id="vh")
    vg = b2.var("vg", t_g, id="vg")
    bad_k = b2.call(
        "tir.kernel", (vh, vg), t_g, id="bad_k",
        attrs={"semantic_op": "math.add", "candidate": "c", "parameters": {}, "facts": {}, "semantic_attrs": {}},
    )
    b2.function("main", (vh, vg), (bad_k,))
    with pytest.raises(IRVerificationError, match="cannot mix device_domains"):
        ir.verify_module(b2.build(entry="main"))


def test_strict_schema_deserialization_and_execution_dag_verification():
    # Rejects coerced invalid types in deserialization!
    with pytest.raises(IRSchemaError):
        invocation_from_data({"kind": "program", "symbol": "k", "depends_on": [42]})
    with pytest.raises(IRSchemaError):
        InterconnectLink.from_data({
            "src_domain": "host:0", "dst_domain": "gpu:0", "bandwidth_gbps": 50.0, "zero_copy": "false",
        })

    # Rejects missing predecessor, self-dependency, and wrong domain inside GraphCaptureRegion!
    bad_missing = ProgramExecution(
        entry="main",
        functions=(FunctionProgramExecution("main", (
            GraphCaptureRegion("g", "gpu:0", (ProgramInvocation("k", device_domain="gpu:0", depends_on=("nope",)),)),
        )),),
    )
    with pytest.raises(IRVerificationError, match="missing or non-topological predecessor"):
        verify_execution_dag(bad_missing)

    bad_domain = ProgramExecution(
        entry="main",
        functions=(FunctionProgramExecution("main", (
            GraphCaptureRegion("g", "gpu:0", (ProgramInvocation("k", device_domain="npu:0"),)),
        )),),
    )
    with pytest.raises(IRVerificationError, match="cannot execute inside GraphCaptureRegion"):
        verify_execution_dag(bad_domain)


def test_egraph_three_way_overlap_with_real_sbp_boxing_and_two_phase_moe_gather():
    topo = _host_gpu_topology()
    budget = ScheduleHardwareBudget.from_topology(topo)
    placement = Placement((2,), "c", "c")
    t_gpu = ir.tensor_type("float32", (2, 16), device_domain="gpu:0")
    t_sharded = ir.DistributedType(t_gpu, (SBP.split_contiguous((0,)), SBP.broadcast()), placement)
    t_bcast = ir.DistributedType(t_gpu, (SBP.broadcast(), SBP.broadcast()), placement)

    # Real SBP distributed.boxing (COLLECTIVE) + mem.gather (COPY) + math.silu (COMPUTE)!
    b = ir.IRBuilder(dialect="distributed", stage="distribute")
    table = b.var("table", ir.tensor_type("float32", (16, 16), device_domain="host:0"), id="table")
    idx = b.var("idx", ir.tensor_type("int32", (2,), device_domain="gpu:0"), id="idx")
    x_dist = b.var("x_dist", t_sharded, id="x_dist")
    x_dense = b.var("x_dense", t_gpu, id="x_dense")
    router = b.call("math.silu", (x_dense,), t_gpu, id="router")
    gather_w = b.call(
        "mem.gather", (table, idx), t_gpu, id="gather_w",
        attrs={"dst_device_domain": "gpu:0", "axis": 0, "prefetch_depth": 2, "dst_memory_space": None},
    )
    shared = b.call("math.silu", (router,), t_gpu, id="shared")
    boxed = b.call("distributed.boxing", (x_dist,), t_bcast, id="boxed", attrs={"new_type": t_bcast})
    boxed_view = b.call("distributed.boxing", (boxed,), t_gpu, id="boxed_view", attrs={"new_type": t_gpu})
    mix = b.call("math.add", (shared, boxed_view), t_gpu, id="mix")
    out = b.call("math.add", (mix, gather_w), t_gpu, id="out")
    b.function("main", (table, idx, x_dist, x_dense), (out,))
    mod = ir.verify_module(b.build(entry="main"))

    assert queue_kind_for_op("distributed.boxing") is QueueKind.COLLECTIVE
    assert queue_kind_for_op("mem.gather") is QueueKind.COPY

    def cost_fn(node, _m):
        table_costs = {
            "router": NodeScheduleCost(2.0, QueueKind.COMPUTE, compute_units=128, device_domain="gpu:0"),
            "gather_w": NodeScheduleCost(
                12.0, QueueKind.COPY, device_domain="gpu:0",
                src_device_domain="host:0", dst_device_domain="gpu:0",
            ),
            "shared": NodeScheduleCost(10.0, QueueKind.COMPUTE, compute_units=128, device_domain="gpu:0"),
            "boxed": NodeScheduleCost(11.0, QueueKind.COLLECTIVE, device_domain="gpu:0"),
            "boxed_view": NodeScheduleCost(0.0, QueueKind.COMPUTE, compute_units=0, device_domain="gpu:0"),
            "mix": NodeScheduleCost(3.0, QueueKind.COMPUTE, compute_units=128, device_domain="gpu:0"),
            "out": NodeScheduleCost(4.0, QueueKind.COMPUTE, compute_units=128, device_domain="gpu:0"),
        }
        return table_costs.get(node.id, NodeScheduleCost(0.0, device_domain="gpu:0"))

    rewriter = EGraphRewriter((), schedule_cost=cost_fn, hardware_budget=budget)
    scheduled = rewriter.rewrite(mod)
    sched = module_stream_schedule(scheduled)
    assert sched is not None
    # Verify P2 #15: zero-cost boxed_view between boxed (COLLECTIVE [0,11]) and mix (COMPUTE)
    # STILL charges 1us cross-queue sync -> mix starts at max(shared=12, boxed+sync=12) = 12!
    assert sched.binding_for("boxed").start_us == pytest.approx(0.0)
    assert sched.binding_for("gather_w").start_us == pytest.approx(0.0)
    assert sched.binding_for("mix").start_us >= 12.0 - 1e-6
    assert sched.makespan_us == pytest.approx(19.0)
    assert sched.stream_count == 3

    # Verify two-phase dynamic gather split: pre-region -> HostAction -> post-region!
    planned = plan_transfers(scheduled)
    execution = ProgramExecution.from_data(planned.metadata[TRANSFER_PLAN_KEY]["execution"])
    steps = execution.functions[0].steps
    assert isinstance(steps[0], GraphCaptureRegion)
    assert isinstance(steps[1], HostActionInvocation)
    assert steps[1].action_kind == "resolve_indirect_transfer"
    assert isinstance(steps[2], GraphCaptureRegion)
    contracts = [StagingSlotContract.from_data(c) for c in planned.metadata[TRANSFER_PLAN_KEY]["staging_slots"]]
    assert contracts[0].slot_count == 2 and contracts[0].indirect is True


def test_egraph_topology_strict_route_endpoint_fanin_and_large_duration_no_overflow():
    # Topology with ONLY host:0 -> gpu:0 (missing gpu:0 -> host:0 reverse link!)
    # and two sources fanning into gpu:0 with copy_engines=1.
    topo = HeterogeneousTopology(
        devices=(
            DeviceEndpoint("gpu:0", "nvidia-sm120", compute_units=128, copy_engines=1, domain_kind="device"),
            DeviceEndpoint("host:0", "cpu-x86_64", compute_units=32, copy_engines=1, domain_kind="host"),
            DeviceEndpoint("host:1", "cpu-x86_64", compute_units=32, copy_engines=1, domain_kind="host"),
        ),
        links=(
            InterconnectLink("host:0", "gpu:0", bandwidth_gbps=50.0, latency_us=1.0, engines=1),
            InterconnectLink("host:1", "gpu:0", bandwidth_gbps=50.0, latency_us=1.0, engines=1),
        ),
    )

    # 1. Missing reverse link must fail loudly (no invented 32 GB/s path!).
    b_rev = ir.IRBuilder(dialect="high_level", stage="imported")
    g = b_rev.var("g", ir.tensor_type("float32", (1, 16), device_domain="gpu:0"), id="g")
    rev = b_rev.call("mem.copy", (g,), ir.tensor_type("float32", (1, 16), device_domain="host:0"),
                     id="rev", attrs={"dst_device_domain": "host:0", "dst_memory_space": None})
    b_rev.function("main", (g,), (rev,))
    rev_mod = ir.verify_module(b_rev.build(entry="main"))
    with pytest.raises(IRVerificationError, match="InterconnectLink"):
        EGraphRewriter(
            (), schedule_cost=default_topology_schedule_cost(topo),
            hardware_budget=ScheduleHardwareBudget.from_topology(topo),
        ).rewrite(rev_mod)

    # 2. Fan-in from host:0 and host:1 to gpu:0 (copy_engines=1) must serialize on gpu:0's single copy engine!
    b_fan = ir.IRBuilder(dialect="high_level", stage="imported")
    h0 = b_fan.var("h0", ir.tensor_type("float32", (1, 16), device_domain="host:0"), id="h0")
    h1 = b_fan.var("h1", ir.tensor_type("float32", (1, 16), device_domain="host:1"), id="h1")
    c0 = b_fan.call("mem.copy", (h0,), ir.tensor_type("float32", (1, 16), device_domain="gpu:0"),
                    id="c0", attrs={"dst_device_domain": "gpu:0", "dst_memory_space": None})
    c1 = b_fan.call("mem.copy", (h1,), ir.tensor_type("float32", (1, 16), device_domain="gpu:0"),
                    id="c1", attrs={"dst_device_domain": "gpu:0", "dst_memory_space": None})
    out = b_fan.call("math.add", (c0, c1), ir.tensor_type("float32", (1, 16), device_domain="gpu:0"), id="out")
    b_fan.function("main", (h0, h1), (out,))
    fan_mod = ir.verify_module(b_fan.build(entry="main"))

    def fan_cost(node, _m):
        if node.id == "c0":
            return NodeScheduleCost(10.0, QueueKind.COPY, device_domain="gpu:0",
                                    src_device_domain="host:0", dst_device_domain="gpu:0")
        if node.id == "c1":
            return NodeScheduleCost(10.0, QueueKind.COPY, device_domain="gpu:0",
                                    src_device_domain="host:1", dst_device_domain="gpu:0")
        if node.id == "out":
            return NodeScheduleCost(2.0, QueueKind.COMPUTE, compute_units=128, device_domain="gpu:0")
        return NodeScheduleCost(0.0, device_domain=ir.type_device_domain(node.type) or "gpu:0")

    fan_out = EGraphRewriter((), schedule_cost=fan_cost, hardware_budget=ScheduleHardwareBudget.from_topology(topo)).rewrite(fan_mod)
    fan_sched = module_stream_schedule(fan_out)
    assert fan_sched.makespan_us == pytest.approx(22.0)  # 10 + 10 (serialized on gpu:0 copy_engines=1) + 2

    # 3. Huge finite durations (4e9 us) must NOT overflow CP-SAT objective!
    def huge_cost(node, _m):
        if node.id in {"c0", "c1"}:
            return NodeScheduleCost(4_000_000_000.0, QueueKind.COPY, device_domain="gpu:0",
                                    src_device_domain="host:0", dst_device_domain="gpu:0")
        return NodeScheduleCost(0.0, device_domain=ir.type_device_domain(node.type) or "gpu:0")

    huge_out = EGraphRewriter((), schedule_cost=huge_cost, hardware_budget=ScheduleHardwareBudget.from_topology(topo)).rewrite(fan_mod)
    assert module_stream_schedule(huge_out).makespan_us > 0.0


def test_bufferize_sound_arena_offsets_and_fail_closed_domain_memory_spaces():
    # Reproduce Codex P0 #1 counterexample:
    # - p produced at [0, 1] on stream 1, read by c at [5, 6] on stream 1
    # - q produced at [1, 2] on stream 2 (AFTER c in topo order, unordered with c!)
    # p and q MUST receive non-overlapping physical arena byte ranges!
    b = ir.IRBuilder(dialect="lowered_tir", stage="lowered_tir")
    t_host = ir.tensor_type("float32", (1, 16), device_domain="host:0")
    t_gpu = ir.tensor_type("float32", (1, 16), device_domain="gpu:0")
    x_h = b.var("x_h", t_host, id="x_h")
    x_g = b.var("x_g", t_gpu, id="x_g")
    h_tmp = b.call("math.silu", (x_h,), t_host, id="h_tmp")
    h_out = b.call("math.exp", (h_tmp,), t_host, id="h_out")
    p = b.call("math.silu", (x_g,), t_gpu, id="p")
    c = b.call("math.exp", (p,), t_gpu, id="c")
    q = b.call("math.silu", (x_g,), t_gpu, id="q")
    q_out = b.call("math.exp", (q,), t_gpu, id="q_out")
    b.function("main", (x_h, x_g), (h_out, c, q_out))
    sched = StreamSchedule(
        makespan_us=6.0,
        total_work_us=10.0,
        entries=(
            NodeStreamBinding("h_tmp", QueueKind.COMPUTE, 0, 0.0, 1.0, device_domain="host:0"),
            NodeStreamBinding("p", QueueKind.COMPUTE, 1, 0.0, 1.0, device_domain="gpu:0"),
            NodeStreamBinding("c", QueueKind.COMPUTE, 1, 5.0, 1.0, depends_on=("p",), device_domain="gpu:0"),
            NodeStreamBinding("q", QueueKind.COPY, 2, 1.0, 1.0, device_domain="gpu:0"),
        ),
    )
    mod = ir.verify_module(replace(b.build(entry="main"), metadata={STREAM_SCHEDULE_KEY: sched.to_data()}))

    base_opts = BufferizationOptions.generic()
    host_ws = MemorySpace(
        name="host_workspace", kind="pinned", granularity=256, maximum_bytes=1 << 24,
        strategy=AllocationStrategy.REUSE, allocation_scope=MemoryAllocationScope.FUNCTION,
        sharing_scope=MemorySharingScope.CHIP, device_domain="host:0",
    )
    spaces = tuple(
        replace(s, device_domain="gpu:0") if s.name == base_opts.workspace else s
        for s in base_opts.memory_spaces
    ) + (host_ws,)
    plan = plan_buffers(mod, options=replace(base_opts, memory_spaces=spaces))
    vals = dict(plan.function_map["main"].values)
    h_buf = plan.buffer_map[vals["h_tmp"][0]]
    p_buf = plan.buffer_map[vals["p"][0]]
    q_buf = plan.buffer_map[vals["q"][0]]

    assert h_buf.storage == "host_workspace"
    assert p_buf.storage == "workspace"
    assert q_buf.storage == "workspace"
    # Check ACTUAL arena byte ranges (not just MemSpan.may_alias across buffer IDs)!
    p_lo, p_hi = p_buf.offset, p_buf.offset + p_buf.nbytes
    q_lo, q_hi = q_buf.offset, q_buf.offset + q_buf.nbytes
    assert p_hi <= q_lo or q_hi <= p_lo

    # Verify fail-closed behavior when a declared domain ("host:0") has no matching MemorySpace!
    gpu_only_spaces = tuple(
        replace(s, device_domain="gpu:0") if s.name == base_opts.workspace else s
        for s in base_opts.memory_spaces
    )
    with pytest.raises(IRVerificationError, match="No function-pool MemorySpace"):
        plan_buffers(mod, options=replace(base_opts, memory_spaces=gpu_only_spaces))
