# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Tests for first-class IR StreamSchedule, CP-SAT makespan extraction, and concurrent program DAGs."""

from __future__ import annotations

import pytest

from flagmega import ir
from flagmega.compiler.core.rewrite import RewriteResult, RewriteRule
from flagmega.compiler.core.rewrite.egraph import (
    EGraphRewriter,
    NodeScheduleCost,
    ScheduleHardwareBudget,
    default_hardware_schedule_cost,
)
from flagmega.errors import IRVerificationError
from flagmega.ir.schemas.program_order import (
    NodeStreamBinding,
    QueueKind,
    StreamSchedule,
    assign_streams_by_intervals,
    module_stream_schedule,
    program_ancestors,
    program_stream_indices,
    verify_stream_schedule,
)


def _diamond_module() -> ir.IRModule:
    b = ir.IRBuilder(dialect="high_level", stage="imported")
    t = ir.tensor_type("float32", (1, 16))
    x = b.var("x", t, id="x")
    left = b.call("math.silu", (x,), t, id="left")
    right = b.call("math.exp", (x,), t, id="right")
    join = b.call("math.add", (left, right), t, id="join")
    b.function("main", (x,), (join,))
    return b.build(entry="main")


def test_stream_schedule_schema_validation_and_interval_coloring():
    mod = _diamond_module()
    s = StreamSchedule(
        makespan_us=15.0,
        total_work_us=25.0,
        entries=(
            NodeStreamBinding("left", QueueKind.COMPUTE, 0, 0.0, 10.0, compute_units=64),
            NodeStreamBinding("right", QueueKind.COMPUTE, 1, 0.0, 10.0, compute_units=64),
            NodeStreamBinding("join", QueueKind.COMPUTE, 0, 10.0, 5.0, compute_units=128, depends_on=("left", "right")),
        ),
    )
    assert StreamSchedule.from_data(s.to_data()) == s
    assert s.stream_count == 2
    assert verify_stream_schedule(mod, s) == s

    # Rejects precedence violation (join starts before right finishes).
    bad_prec = StreamSchedule(
        makespan_us=15.0,
        total_work_us=25.0,
        entries=(
            NodeStreamBinding("left", QueueKind.COMPUTE, 0, 0.0, 10.0),
            NodeStreamBinding("right", QueueKind.COMPUTE, 1, 0.0, 10.0),
            NodeStreamBinding("join", QueueKind.COMPUTE, 0, 8.0, 5.0, depends_on=("left", "right")),
        ),
    )
    with pytest.raises(IRVerificationError, match="starts at 8.0us before"):
        verify_stream_schedule(mod, bad_prec)

    # Rejects overlapping intervals on the same (queue_kind, stream_index) lane.
    bad_overlap = StreamSchedule(
        makespan_us=10.0,
        total_work_us=20.0,
        entries=(
            NodeStreamBinding("left", QueueKind.COMPUTE, 0, 0.0, 10.0),
            NodeStreamBinding("right", QueueKind.COMPUTE, 0, 5.0, 5.0),
        ),
    )
    with pytest.raises(IRVerificationError, match="overlapping intervals"):
        verify_stream_schedule(mod, bad_overlap)

    # Interval-graph coloring keeps compute/copy/collective lanes separate and reuses finished streams.
    streams = assign_streams_by_intervals((
        ("a", QueueKind.COMPUTE, 0, 10),
        ("b", QueueKind.COMPUTE, 0, 8),
        ("c", QueueKind.COMPUTE, 8, 15),
        ("d", QueueKind.COPY, 0, 12),
        ("e", QueueKind.COLLECTIVE, 0, 6),
    ))
    assert streams["a"] != streams["b"]
    assert streams["c"] == streams["b"]
    assert len({streams["a"], streams["b"], streams["d"], streams["e"]}) == 4


def test_egraph_cpsat_makespan_overlaps_parallel_branches_and_respects_resources():
    mod = _diamond_module()
    budget = ScheduleHardwareBudget(compute_units=128, bandwidth_capacity=100)

    # Half-chip compute branches overlap: makespan = max(10, 10) + 5 = 15us across 2 streams.
    def half_chip_cost(node, _module):
        if node.op in {"math.silu", "math.exp"}:
            return NodeScheduleCost(10.0, QueueKind.COMPUTE, compute_units=64, bandwidth_pct=40)
        if node.op == "math.add":
            return NodeScheduleCost(5.0, QueueKind.COMPUTE, compute_units=128, bandwidth_pct=40)
        return NodeScheduleCost(0.0)

    rewriter = EGraphRewriter((), schedule_cost=half_chip_cost, hardware_budget=budget)
    out = rewriter.rewrite(mod)
    ext = rewriter.last_extraction
    assert ext is not None
    assert ext.makespan_us == pytest.approx(15.0)
    sched = module_stream_schedule(out)
    assert sched is not None
    assert sched.total_work_us == pytest.approx(25.0)
    assert sched.stream_count == 2
    assert sched.binding_for("left").stream_index != sched.binding_for("right").stream_index
    assert sched.binding_for("join").start_us == pytest.approx(10.0)
    assert out.node_map["left"].metadata["execution_queue"] == "compute"
    assert out.node_map["left"].metadata["execution_stream"] != out.node_map["right"].metadata["execution_stream"]

    # High memory-bandwidth contention (80% + 80% > 100%) forces serialization onto 1 stream.
    def bw_bound_cost(node, _module):
        if node.op in {"math.silu", "math.exp"}:
            return NodeScheduleCost(10.0, QueueKind.COMPUTE, compute_units=64, bandwidth_pct=80)
        if node.op == "math.add":
            return NodeScheduleCost(5.0, QueueKind.COMPUTE, compute_units=64, bandwidth_pct=80)
        return NodeScheduleCost(0.0)

    rewriter_bw = EGraphRewriter((), schedule_cost=bw_bound_cost, hardware_budget=budget)
    out_bw = rewriter_bw.rewrite(mod)
    assert rewriter_bw.last_extraction.makespan_us == pytest.approx(25.0)
    assert module_stream_schedule(out_bw).stream_count == 1


def test_egraph_cpsat_overlaps_heterogeneous_copy_and_compute_with_sync_overhead():
    mod = _diamond_module()
    budget = ScheduleHardwareBudget(compute_units=128, copy_engines=1, cross_stream_sync_us=1.0)

    def hetero_cost(node, _module):
        if node.op == "math.silu":
            return NodeScheduleCost(12.0, QueueKind.COPY, compute_units=0)
        if node.op == "math.exp":
            return NodeScheduleCost(10.0, QueueKind.COMPUTE, compute_units=128)
        if node.op == "math.add":
            return NodeScheduleCost(4.0, QueueKind.COMPUTE, compute_units=128)
        return NodeScheduleCost(0.0)

    rewriter = EGraphRewriter((), schedule_cost=hetero_cost, hardware_budget=budget)
    out = rewriter.rewrite(mod)
    sched = module_stream_schedule(out)
    assert sched is not None
    # COPY (12us) overlaps with full-chip COMPUTE (10us); join waits 1us cross-queue sync after COPY -> 13 + 4 = 17us.
    assert sched.makespan_us == pytest.approx(17.0)
    assert sched.binding_for("left").queue_kind is QueueKind.COPY
    assert sched.binding_for("right").queue_kind is QueueKind.COMPUTE
    assert sched.binding_for("join").start_us == pytest.approx(13.0)
    assert sched.stream_count == 2


def test_egraph_makespan_prefers_parallel_rewrite_over_lower_total_work_serial_form():
    b = ir.IRBuilder(dialect="high_level", stage="imported")
    t = ir.tensor_type("float32", (1, 16))
    x = b.var("x", t, id="x")
    s1 = b.call("math.silu", (x,), t, id="s1")
    s2 = b.call("math.exp", (s1,), t, id="s2")
    b.function("main", (x,), (s2,))
    mod = b.build(entry="main")

    # Rewrite serial exp(silu(x)) [total=20, makespan=20] into parallel add(signed_root_sigmoid(x), sigmoid(x))
    # [total=8+8+5=21 > 20, but makespan=8+5=13 < 20 when 2 half-chip branches can overlap].
    def _split_rule(node, module):
        if node.op != "math.exp":
            return None
        prev = module.node_map[node.inputs[0]]
        if prev.op != "math.silu":
            return None
        src = prev.inputs[0]
        p_left = ir.Node(f"{node.id}_par_l", "math.signed_root_sigmoid", (src,), node.type)
        p_right = ir.Node(f"{node.id}_par_r", "math.sigmoid", (src,), node.type)
        combine = ir.Node(node.id, "math.add", (p_left.id, p_right.id), node.type)
        return RewriteResult(combine, prefix_nodes=(p_left, p_right))

    rule = RewriteRule("serial-to-parallel", matches=lambda n, _m: n.op == "math.exp", rewrite=_split_rule)

    def _cost(node, _m):
        table = {
            "math.silu": NodeScheduleCost(10.0, QueueKind.COMPUTE, compute_units=128),
            "math.exp": NodeScheduleCost(10.0, QueueKind.COMPUTE, compute_units=128),
            "math.signed_root_sigmoid": NodeScheduleCost(8.0, QueueKind.COMPUTE, compute_units=64),
            "math.sigmoid": NodeScheduleCost(8.0, QueueKind.COMPUTE, compute_units=64),
            "math.add": NodeScheduleCost(5.0, QueueKind.COMPUTE, compute_units=128),
        }
        return table.get(node.op, NodeScheduleCost(0.0))

    # 1. Additive mode chooses serial (20 < 21).
    additive = EGraphRewriter((rule,), cost=lambda n, m: _cost(n, m).duration_us)
    out_add = additive.rewrite(mod)
    assert out_add.node_map["s2"].op == "math.exp"

    # 2. Makespan mode with 128 SMs chooses parallel rewrite (13us < 20us despite 21us total work).
    parallel = EGraphRewriter(
        (rule,), schedule_cost=_cost, hardware_budget=ScheduleHardwareBudget(compute_units=128),
    )
    out_par = parallel.rewrite(mod)
    assert out_par.node_map["s2"].op == "math.add"
    assert parallel.last_extraction.makespan_us == pytest.approx(13.0)
    assert module_stream_schedule(out_par).stream_count == 2

    # 3. Makespan mode with only 64 SMs flips back to serial (20us < 21us because branches cannot overlap).
    tight = EGraphRewriter(
        (rule,), schedule_cost=_cost, hardware_budget=ScheduleHardwareBudget(compute_units=64),
    )
    out_tight = tight.rewrite(mod)
    assert out_tight.node_map["s2"].op == "math.exp"
    assert tight.last_extraction.makespan_us == pytest.approx(20.0)


def test_stream_schedule_drives_concurrent_program_dag_and_bufferize():
    from flagmega.compiler import CompileOptions, Compiler
    from flagmega.compiler.targets import NvidiaSm120Target, NvidiaSm90Target

    # Also verify default_hardware_schedule_cost works cleanly with HardwareModel.
    hw = NvidiaSm120Target().hardware
    budget = ScheduleHardwareBudget.from_hardware_model(hw)
    assert budget.compute_units > 1
    est = default_hardware_schedule_cost(hw)
    mod = _diamond_module()
    assert est(mod.node_map["left"], mod).duration_us > 0

    def half_chip_cost(node, _module):
        if node.op in {"math.silu", "math.exp"}:
            return NodeScheduleCost(10.0, QueueKind.COMPUTE, compute_units=64)
        if node.op == "math.add":
            return NodeScheduleCost(5.0, QueueKind.COMPUTE, compute_units=128)
        return NodeScheduleCost(0.0)

    scheduled = EGraphRewriter(
        (), schedule_cost=half_chip_cost, hardware_budget=ScheduleHardwareBudget(compute_units=128),
    ).rewrite(mod)
    assert module_stream_schedule(scheduled).stream_count == 2

    # Compile through distribute -> select_tir -> lower_tir -> plan_execution_programs -> bufferize.
    target = NvidiaSm90Target()
    compiled = Compiler(CompileOptions(target=target.name)).compile(scheduled).module
    partition = compiled.metadata.get("kernel_program_partition")
    assert partition is not None and len(partition) >= 3
    ancestors = program_ancestors(partition)
    assert ancestors is not None
    streams = program_stream_indices(partition)
    assert streams is not None and len(set(streams.values())) == 2
    by_call = {call: prog for prog in partition for call in prog["calls"]}
    left_sym, right_sym, join_sym = by_call["left"]["symbol"], by_call["right"]["symbol"], by_call["join"]["symbol"]
    assert left_sym not in ancestors[right_sym]
    assert right_sym not in ancestors[left_sym]
    assert {left_sym, right_sym}.issubset(ancestors[join_sym])
    assert streams[left_sym] != streams[right_sym]

    # Verify bufferize preserved non-aliasing storage spans for the two concurrent branches.
    plan = ir.verify_buffer_plan(compiled)
    value_buffers = dict(plan.function_map["main"].values)
    left_buf = plan.buffer_map[value_buffers["left"][0]]
    right_buf = plan.buffer_map[value_buffers["right"][0]]
    assert not left_buf.mem_span.may_alias(right_buf.mem_span)


def test_stream_schedule_preserves_lane_serialization_and_reversed_branch_streams():
    from dataclasses import replace
    from flagmega.compiler import CompileOptions, Compiler
    from flagmega.compiler.targets import NvidiaSm90Target
    from flagmega.ir.schemas.program_order import STREAM_SCHEDULE_KEY

    # Reversed stream assignment: left=stream 1, right=stream 0, join=stream 0.
    mod = _diamond_module()
    reversed_sched = StreamSchedule(
        makespan_us=15.0,
        total_work_us=25.0,
        entries=(
            NodeStreamBinding("left", QueueKind.COMPUTE, 1, 0.0, 10.0, compute_units=64),
            NodeStreamBinding("right", QueueKind.COMPUTE, 0, 0.0, 10.0, compute_units=64),
            NodeStreamBinding("join", QueueKind.COMPUTE, 0, 10.0, 5.0, compute_units=128, depends_on=("left", "right")),
        ),
    )
    mod = replace(mod, metadata={**mod.metadata, STREAM_SCHEDULE_KEY: reversed_sched.to_data()})
    compiled = Compiler(CompileOptions(target=NvidiaSm90Target().name)).compile(mod).module
    partition = compiled.metadata.get("kernel_program_partition")
    assert partition is not None
    ancestors = program_ancestors(partition)
    streams = program_stream_indices(partition)
    by_call = {call: prog for prog in partition for call in prog["calls"]}
    left_sym, right_sym, join_sym = by_call["left"]["symbol"], by_call["right"]["symbol"], by_call["join"]["symbol"]
    assert left_sym not in ancestors[right_sym]
    assert right_sym not in ancestors[left_sym]
    assert {left_sym, right_sym}.issubset(ancestors[join_sym])
    assert streams[left_sym] != streams[right_sym]
