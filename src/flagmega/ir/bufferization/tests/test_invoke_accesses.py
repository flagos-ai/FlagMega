# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for canonical L1 invoke buffer-access derivation, affine overlap, and multi-slot plans."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from flagmega.errors import IRSchemaError, IRVerificationError
from flagmega.ir import (
    Buffer,
    ExecutionFunction,
    KernelDefinition,
    KernelDispatch,
    KernelInvoke,
    MemSpan,
    PhysicalBuffer,
    PrimCallBinding,
    PrimFunctionCall,
    PrimParameter,
    PrimParameterRole,
    RefType,
    Return,
    Sequential,
    tensor_type,
)
from flagmega.ir.bufferization import (
    AffinePlacement,
    AllocationPolicy,
    AllocationStrategy,
    BufferDescriptor,
    BufferPlan,
    MemoryAllocationScope,
    MemorySharingScope,
    MemorySpace,
)
from flagmega.ir.bufferization.accesses import invoke_accesses
from flagmega.ir.bufferization.accesses.range_overlap import byte_spans_may_overlap
from flagmega.ir.bufferization.call_accesses import physical_allocation_identity, physical_identity
from flagmega.ir.core.memory_effect import MemoryEffect
from flagmega.ir.tir.heterogeneous import (
    ChannelBarrier,
    ExecutionPlacement,
    HeterogeneousDrain,
    HeterogeneousLaunch,
    HeterogeneousPlan,
    HeterogeneousProgram,
    KernelPhaseInvoke,
    PipelineExchange,
    WorkerFunction,
    exchange_ranges,
    heterogeneous_source_hash,
    verify_heterogeneous_programs,
)
from flagmega.ir.tir.heterogeneous_verify import source_call_conflicts
from flagmega.ir.tir.kernels.prim_function import PrimFunction
from flagmega.ir.tir.memory.memory_pool_frame import MemoryPoolFrame
from flagmega.ir.tir.nodes.return_stmt import ReturnBinding
from flagmega.ir.types.dim_expr import DimVar


def _make_plan():
    host = MemorySpace(
        "workspace", "host", 64, 1 << 20, AllocationStrategy.REUSE,
        AllocationPolicy.GRANULARITY_ALIGNED, MemoryAllocationScope.FUNCTION, MemorySharingScope.CHIP,
    )
    readonly = MemorySpace(
        "rdata", "host_readonly", 64, 1 << 20, AllocationStrategy.LINEAR,
        AllocationPolicy.GRANULARITY_ALIGNED, MemoryAllocationScope.MODULE, MemorySharingScope.CHIP,
    )
    external = MemorySpace(
        "external", "external", 1, 1 << 20, AllocationStrategy.EXTERNAL,
        AllocationPolicy.GRANULARITY_ALIGNED, MemoryAllocationScope.EXTERNAL, MemorySharingScope.CHIP,
    )
    pb_ro = PhysicalBuffer("pb_ro", "rdata", 64, 64, role="constant")
    pb_ws = PhysicalBuffer("pb_ws", "workspace", 128, 64, function="main")
    pb_ext_a = PhysicalBuffer("pb_ext_a", "external", 64, 64, role="external")
    pb_ext_b = PhysicalBuffer("pb_ext_b", "external", 64, 64, role="external")
    pb_sc = PhysicalBuffer("pb_sc", "external", 4, 4, role="external")
    f32 = tensor_type("float32", (4,))
    i32 = tensor_type("int32", ())
    buffers = (
        BufferDescriptor("w", f32.dtype, (4,), (1,), "rdata", 64, MemSpan(pb_ro, 0, 16), source_node="w", role="constant"),
        BufferDescriptor(
            "out", f32.dtype, (4,), (1,), "workspace", 64, MemSpan(pb_ws, 0, 16), source_node="out", role="temporary",
        ),
        BufferDescriptor(
            "st_used", f32.dtype, (4,), (1,), "external", 64, MemSpan(pb_ext_a, 0, 16), source_node="st", role="input",
        ),
        BufferDescriptor(
            "st_unused", f32.dtype, (4,), (1,), "external", 64, MemSpan(pb_ext_b, 0, 16), source_node="st", role="input",
        ),
        BufferDescriptor(
            "ro_scalar", i32.dtype, (), (), "scalar", 4, MemSpan(pb_sc, 0, 4), source_node="ro_scalar", role="input",
        ),
        BufferDescriptor(
            "mut_scalar", i32.dtype, (), (), "scalar", 4, MemSpan(pb_sc, 0, 4), source_node="mut_scalar", role="input",
        ),
    )
    return BufferPlan(
        memory_spaces=(host, readonly, external),
        physical_buffers=(pb_ro, pb_ws, pb_ext_a, pb_ext_b, pb_sc),
        buffers=buffers,
        functions=(),
        workspace_bytes=128,
        rdata_bytes=64,
        alignment=64,
        entry_inputs=("st_used", "st_unused", "ro_scalar", "mut_scalar"),
        entry_outputs=("out",),
    )


def test_invoke_argument_accesses_uses_canonical_physical_identity_and_enforces_dispatch_effects():
    plan = _make_plan()
    f32 = tensor_type("float32", (4,))
    i32 = tensor_type("int32", ())
    nested_inner = RefType("inner_state", (("active", f32), ("spare", f32)))
    state_type = RefType("test_state", (("inner", nested_inner),))
    dispatch = KernelDispatch(
        semantic_op="test.field_scoped_op",
        arguments=("state", "w", "flag"),
        outputs=("out", "state_ret"),
        reads=("state", "w"),
        writes=("state", "out"),
        memory_effects=(
            ("state", MemoryEffect.for_fields(inner=MemoryEffect.for_fields(active=MemoryEffect.READ_WRITE))),
            ("w", MemoryEffect.READ),
            ("flag", MemoryEffect.NONE),
            ("out", MemoryEffect.WRITE),
            ("state_ret", MemoryEffect.NONE),
        ),
    )
    definition = KernelDefinition(
        name="k_field_scoped",
        module_kind="generic_cpp",
        parameters=(
            PrimParameter("state", state_type, PrimParameterRole.INOUT),
            PrimParameter("w", f32, PrimParameterRole.INPUT),
            PrimParameter("flag", i32, PrimParameterRole.INPUT),
            PrimParameter("out", f32, PrimParameterRole.OUTPUT),
            PrimParameter("state_ret", state_type, PrimParameterRole.OUTPUT),
        ),
        dispatch=dispatch,
        results=Return((ReturnBinding(Buffer("out", f32.dtype, plan.buffer_map["out"].mem_span, (4,), (1,)), "out"),)),
    )
    call = KernelInvoke(
        "c0",
        "k_field_scoped",
        arguments=(
            PrimCallBinding("state.inner.active", "st_used"),
            PrimCallBinding("state.inner.spare", "st_unused"),
            PrimCallBinding("w", "w"),
            PrimCallBinding("flag", "ro_scalar"),
        ),
        results=(
            PrimCallBinding("out", "out"),
            PrimCallBinding("state_ret.inner.active", "st_used"),
            PrimCallBinding("state_ret.inner.spare", "st_unused"),
        ),
        reads=("st_used", "w"),
        writes=("st_used", "out"),
    )
    module = SimpleNamespace(
        stage="bufferized_tir",
        entry="main",
        heterogeneous_plans=(),
        metadata={"buffer_plan": plan},
        execution_functions=(ExecutionFunction("main", (), (), Sequential((call,))),),
        kernel_callable_map={"k_field_scoped": definition},
    )

    accesses = {
        buf.name: rng
        for buf, rng in invoke_accesses.invoke_argument_accesses(
            module, plan, "main", call, readonly_resources=frozenset({"ro_scalar"}),
        )
    }
    assert set(accesses) == {"w", "out", "st_used", "st_unused", "ro_scalar"}
    # Function-scoped reusable workspace must match mainline call_accesses.physical_identity exactly.
    assert accesses["out"].physical_id == physical_identity(plan, "main", plan.buffer_map["out"]) == "workspace:@main"
    assert accesses["st_used"].mode == "read_write"
    assert accesses["st_unused"].mode == "read"
    assert accesses["ro_scalar"].mode == "read"

    # Removing a declared WRITE while retaining READ must be rejected fail-closed.
    dropped_write = KernelInvoke(
        "c_drop",
        "k_field_scoped",
        arguments=call.arguments,
        results=call.results,
        reads=("st_used", "w"),
        writes=("out",),
    )
    with pytest.raises(IRVerificationError, match="disagrees with declared dispatch memory effects"):
        invoke_accesses.invoke_physical_accesses(module, plan, "main", dropped_write)
    with pytest.raises(IRVerificationError, match="disagrees with declared dispatch memory effects"):
        invoke_accesses.invoke_argument_accesses(
            module, plan, "main", dropped_write, readonly_resources=frozenset({"ro_scalar"}),
        )

    # Adding an undeclared write on a read-only formal must also be rejected fail-closed.
    extra_write = KernelInvoke(
        "c_extra",
        "k_field_scoped",
        arguments=call.arguments,
        results=call.results,
        reads=("st_used", "w"),
        writes=("st_used", "out", "w"),
    )
    with pytest.raises(IRVerificationError, match="disagrees with declared dispatch memory effects"):
        invoke_accesses.invoke_physical_accesses(module, plan, "main", extra_write)

    # Multiple formals bound to the same actual must preserve every declared mode.
    aliased_call = KernelInvoke(
        "c_alias",
        "k_field_scoped",
        arguments=(
            PrimCallBinding("state.inner.active", "st_used"),
            PrimCallBinding("state.inner.spare", "st_unused"),
            PrimCallBinding("w", "st_used"),
            PrimCallBinding("flag", "ro_scalar"),
        ),
        results=(
            PrimCallBinding("out", "out"),
            PrimCallBinding("state_ret.inner.active", "st_used"),
            PrimCallBinding("state_ret.inner.spare", "st_unused"),
        ),
        reads=("st_used",),
        writes=("st_used", "out"),
    )
    aliased_accesses = {
        buf.name: rng
        for buf, rng in invoke_accesses.invoke_argument_accesses(
            module, plan, "main", aliased_call, readonly_resources=frozenset({"ro_scalar"}),
        )
    }
    assert aliased_accesses["st_used"].mode == "read_write"

    bad_call = KernelInvoke(
        "c1",
        "k_field_scoped",
        arguments=(
            PrimCallBinding("state.inner.active", "st_used"),
            PrimCallBinding("w", "w"),
            PrimCallBinding("flag", "mut_scalar"),
        ),
        results=(PrimCallBinding("out", "out"),),
        reads=("st_used", "w"),
        writes=("st_used", "out"),
    )
    with pytest.raises(IRVerificationError, match="proven immutable scalar"):
        invoke_accesses.invoke_argument_accesses(
            module, plan, "main", bad_call, readonly_resources=frozenset({"ro_scalar"}),
        )


def test_immutable_buffer_resolver_propagates_across_calls_and_handles_affine_spans():
    plan = _make_plan()
    call_child = PrimFunctionCall(
        "call_0", "child", arguments=(PrimCallBinding("ro_scalar", "ro_scalar"),), results=(),
    )
    module = SimpleNamespace(
        stage="bufferized_tir",
        entry="main",
        heterogeneous_plans=(),
        metadata={"buffer_plan": plan},
        execution_functions=(
            ExecutionFunction("main", (), (), Sequential((call_child,))),
            ExecutionFunction("child", ("ro_scalar",), (), Sequential(())),
        ),
    )
    immutable = invoke_accesses.immutable_buffer_resolver(module, plan, readonly_resources=frozenset({"ro_scalar"}))
    assert immutable("main", "w") is True
    assert immutable("child", "ro_scalar") is True
    assert immutable("main", "mut_scalar") is False

    # A write through a physical alias (mut_scalar shares pb_sc with ro_scalar) invalidates immutability.
    write_alias = KernelInvoke(
        "c_mut", "k_any", arguments=(PrimCallBinding("mut", "mut_scalar"),), results=(), writes=("mut_scalar",),
    )
    aliased_module = SimpleNamespace(
        stage="bufferized_tir",
        entry="main",
        heterogeneous_plans=(),
        metadata={"buffer_plan": plan},
        execution_functions=(
            ExecutionFunction("main", (), (), Sequential((write_alias, call_child))),
            ExecutionFunction("child", ("ro_scalar",), (), Sequential(())),
        ),
    )
    aliased_immutable = invoke_accesses.immutable_buffer_resolver(
        aliased_module, plan, readonly_resources=frozenset({"ro_scalar"}),
    )
    assert aliased_immutable("main", "ro_scalar") is False
    assert aliased_immutable("child", "ro_scalar") is False

    # Mixed readonly/mutable callers prevent proving a helper parameter immutable.
    call_mixed_ro = PrimFunctionCall(
        "call_ro", "helper", arguments=(PrimCallBinding("ro_scalar", "ro_scalar"),), results=(),
    )
    call_mixed_mut = PrimFunctionCall(
        "call_mut", "helper", arguments=(PrimCallBinding("ro_scalar", "mut_scalar"),), results=(),
    )
    mixed_module = SimpleNamespace(
        stage="bufferized_tir",
        entry="main",
        heterogeneous_plans=(),
        metadata={"buffer_plan": plan},
        execution_functions=(
            ExecutionFunction("main", (), (), Sequential((call_mixed_ro, call_mixed_mut))),
            ExecutionFunction("helper", ("ro_scalar",), (), Sequential(())),
        ),
    )
    mixed_immutable = invoke_accesses.immutable_buffer_resolver(
        mixed_module, plan, readonly_resources=frozenset({"ro_scalar"}),
    )
    assert mixed_immutable("helper", "ro_scalar") is False

    # Disjoint affine spans in the same function workspace prove non-overlapping immutability & zero conflict,
    # while overlapping affine spans invalidate immutability and report a source conflict.
    t = DimVar("tokens", lower_bound=1, upper_bound=16)
    f32 = tensor_type("float32", (4,))
    pb_aff_a = PhysicalBuffer(
        "pb_aff_a", "workspace", 128 * t, 64, function="main",
        affine=AffinePlacement("tokens", 0, 0, 0, 128),
    )
    pb_aff_b = PhysicalBuffer(
        "pb_aff_b", "workspace", 128 * t, 64, function="main",
        affine=AffinePlacement("tokens", 0, 128, 0, 128),
    )
    pb_aff_overlap = PhysicalBuffer(
        "pb_aff_overlap", "workspace", 128 * t, 64, function="main",
        affine=AffinePlacement("tokens", 0, 64, 0, 128),
    )
    aff_a = BufferDescriptor("aff_a", f32.dtype, (16, 32), (32, 1), "workspace", 64, MemSpan(pb_aff_a, 0, 128 * t), source_node="aff_a")
    aff_b = BufferDescriptor("aff_b", f32.dtype, (16, 32), (32, 1), "workspace", 64, MemSpan(pb_aff_b, 0, 128 * t), source_node="aff_b")
    aff_ov = BufferDescriptor("aff_ov", f32.dtype, (16, 32), (32, 1), "workspace", 64, MemSpan(pb_aff_overlap, 0, 128 * t), source_node="aff_ov")
    aff_plan = BufferPlan(
        memory_spaces=plan.memory_spaces,
        physical_buffers=(*plan.physical_buffers, pb_aff_a, pb_aff_b, pb_aff_overlap),
        buffers=(*plan.buffers, aff_a, aff_b, aff_ov),
        functions=plan.functions,
        workspace_bytes=plan.workspace_bytes,
        rdata_bytes=plan.rdata_bytes,
        alignment=plan.alignment,
        entry_inputs=plan.entry_inputs,
        entry_outputs=plan.entry_outputs,
    )
    write_b = KernelInvoke("c_wb", "k_any", results=(PrimCallBinding("out", "aff_b"),), writes=("aff_b",))
    read_a = KernelInvoke("c_ra", "k_any", arguments=(PrimCallBinding("inp", "aff_a"),), reads=("aff_a",))
    write_ov = KernelInvoke("c_wov", "k_any", results=(PrimCallBinding("out", "aff_ov"),), writes=("aff_ov",))
    aff_module = SimpleNamespace(
        stage="bufferized_tir",
        entry="main",
        heterogeneous_plans=(),
        metadata={"buffer_plan": aff_plan},
        execution_functions=(ExecutionFunction("main", (), (), Sequential((write_b, read_a))),),
    )
    aff_imm = invoke_accesses.immutable_buffer_resolver(
        aff_module, aff_plan, readonly_resources=frozenset({"aff_a"}),
    )
    assert aff_imm("main", "aff_a") is True
    assert source_call_conflicts(aff_module, "main", write_b, read_a, buffer_plan=aff_plan) is False
    assert source_call_conflicts(aff_module, "main", write_ov, read_a, buffer_plan=aff_plan) is True

    # Overlapping affine write invalidates immutability.
    aff_ov_module = SimpleNamespace(
        stage="bufferized_tir",
        entry="main",
        heterogeneous_plans=(),
        metadata={"buffer_plan": aff_plan},
        execution_functions=(ExecutionFunction("main", (), (), Sequential((write_ov, read_a))),),
    )
    aff_ov_imm = invoke_accesses.immutable_buffer_resolver(
        aff_ov_module, aff_plan, readonly_resources=frozenset({"aff_a"}),
    )
    assert aff_ov_imm("main", "aff_a") is False

    # A symbolic bounded non-affine write overlapping pb_sc conservatively invalidates ro_scalar immutability.
    sym_off = DimVar("sym_off", lower_bound=0, upper_bound=4)
    pb_sc = next(pb for pb in plan.physical_buffers if pb.id == "pb_sc")
    sym_desc = BufferDescriptor(
        "sym_mut", tensor_type("int32", ()).dtype, (), (), "scalar", 4,
        MemSpan(pb_sc, sym_off, 4), source_node="sym_mut", role="input",
    )
    sym_plan = BufferPlan(
        memory_spaces=plan.memory_spaces,
        physical_buffers=plan.physical_buffers,
        buffers=(*plan.buffers, sym_desc),
        functions=plan.functions,
        workspace_bytes=plan.workspace_bytes,
        rdata_bytes=plan.rdata_bytes,
        alignment=plan.alignment,
        entry_inputs=(*plan.entry_inputs, "sym_mut"),
        entry_outputs=plan.entry_outputs,
    )
    sym_write = KernelInvoke(
        "c_sym", "k_any", arguments=(PrimCallBinding("sym", "sym_mut"),), results=(), writes=("sym_mut",),
    )
    sym_module = SimpleNamespace(
        stage="bufferized_tir",
        entry="main",
        heterogeneous_plans=(),
        metadata={"buffer_plan": sym_plan},
        execution_functions=(ExecutionFunction("main", (), (), Sequential((sym_write,))),),
    )
    sym_immutable = invoke_accesses.immutable_buffer_resolver(
        sym_module, sym_plan, readonly_resources=frozenset({"ro_scalar"}),
    )
    assert sym_immutable("main", "ro_scalar") is False


def test_mixed_affine_empty_and_different_symbol_overlap_soundness():
    plan = _make_plan()
    f32 = tensor_type("float32", (2,))

    # P1-1: affine write [8*t, 8*t+8) stored at allocator upper_bound t=4 ([32, 40))
    # overlaps fixed read [8, 16) at t=1!
    pb_aff = PhysicalBuffer(
        "pb_aff_t", "workspace", 8, 8, start=32, function="main",
        affine=AffinePlacement("t", 0, 8, 8, 0),
    )
    pb_fixed = PhysicalBuffer("pb_fixed_8", "workspace", 8, 8, start=8, function="main")
    pb_aff_after = PhysicalBuffer(
        "pb_aff_after", "workspace", 8, 8, start=48, function="main",
        affine=AffinePlacement("t", 16, 8, 8, 0),
    )
    pb_aff_u = PhysicalBuffer(
        "pb_aff_u", "workspace", 8, 8, start=48, function="main",
        affine=AffinePlacement("u", 16, 8, 8, 0),
    )
    d_aff = BufferDescriptor("d_aff", f32.dtype, (2,), (1,), "workspace", 64, MemSpan(pb_aff, 0, 8), source_node="d_aff")
    d_fix = BufferDescriptor("d_fix", f32.dtype, (2,), (1,), "workspace", 64, MemSpan(pb_fixed, 0, 8), source_node="d_fix")
    d_after = BufferDescriptor("d_after", f32.dtype, (2,), (1,), "workspace", 64, MemSpan(pb_aff_after, 0, 8), source_node="d_after")
    d_u = BufferDescriptor("d_u", f32.dtype, (2,), (1,), "workspace", 64, MemSpan(pb_aff_u, 0, 8), source_node="d_u")
    mixed_plan = BufferPlan(
        memory_spaces=plan.memory_spaces,
        physical_buffers=(*plan.physical_buffers, pb_aff, pb_fixed, pb_aff_after, pb_aff_u),
        buffers=(*plan.buffers, d_aff, d_fix, d_after, d_u),
        functions=plan.functions,
        workspace_bytes=plan.workspace_bytes,
        rdata_bytes=plan.rdata_bytes,
        alignment=plan.alignment,
        entry_inputs=plan.entry_inputs,
        entry_outputs=plan.entry_outputs,
    )
    w_aff = KernelInvoke("w_aff", "k_any", results=(PrimCallBinding("o", "d_aff"),), writes=("d_aff",))
    w_after = KernelInvoke("w_after", "k_any", results=(PrimCallBinding("o", "d_after"),), writes=("d_after",))
    w_u = KernelInvoke("w_u", "k_any", results=(PrimCallBinding("o", "d_u"),), writes=("d_u",))
    r_fix = KernelInvoke("r_fix", "k_any", arguments=(PrimCallBinding("i", "d_fix"),), reads=("d_fix",))
    mod = SimpleNamespace(
        stage="bufferized_tir",
        entry="main",
        heterogeneous_plans=(),
        metadata={"buffer_plan": mixed_plan},
        execution_functions=(ExecutionFunction("main", (), (), Sequential((w_aff, r_fix))),),
    )
    assert source_call_conflicts(mod, "main", w_aff, r_fix, buffer_plan=mixed_plan) is True
    imm = invoke_accesses.immutable_buffer_resolver(mod, mixed_plan, readonly_resources=frozenset({"d_fix"}))
    assert imm("main", "d_fix") is False

    # Disjoint mixed affine [16 + 8*t, 24 + 8*t) vs fixed [8, 16) is provably disjoint for all t >= 0.
    assert source_call_conflicts(mod, "main", w_after, r_fix, buffer_plan=mixed_plan) is False
    mod_disjoint = SimpleNamespace(
        stage="bufferized_tir",
        entry="main",
        heterogeneous_plans=(),
        metadata={"buffer_plan": mixed_plan},
        execution_functions=(ExecutionFunction("main", (), (), Sequential((w_after, r_fix))),),
    )
    imm_disjoint = invoke_accesses.immutable_buffer_resolver(
        mod_disjoint, mixed_plan, readonly_resources=frozenset({"d_fix"}),
    )
    assert imm_disjoint("main", "d_fix") is True

    # Different affine symbols t vs u must conservatively report may-overlap.
    assert source_call_conflicts(mod, "main", w_aff, w_u, buffer_plan=mixed_plan) is True

    # P2-1: empty ranges [8, 8) are provably disjoint even against fixed [0, 16) or unbounded peers,
    # whereas affine length 8*t (zero only at t=0) still reports may-overlap.
    assert byte_spans_may_overlap(None, None, 8, 0, 0, 16) is False
    assert byte_spans_may_overlap(None, None, 8, 0, None, None) is False
    assert byte_spans_may_overlap(("t", 0, 8, 0, 0), None, None, None, 0, 16) is False
    assert byte_spans_may_overlap(("t", 0, 8, 0, 8), None, None, None, 8, 16) is True


def test_prim_function_call_pools_and_workspaces_unified_across_all_analyzers():
    # P1-2: PrimFunctionCall caller-owned MemoryPoolFrame and workspaces must be visible
    # identically across invoke_physical_accesses, source_call_conflicts, and immutable_buffer_resolver.
    plan = _make_plan()
    f32 = tensor_type("float32", (4,))
    pb_pool = PhysicalBuffer("pb_pool", "workspace", 64, 64, start=0, function="main")
    pb_ws = PhysicalBuffer("pb_call_ws", "workspace", 16, 64, start=128, function="main")
    d_target = BufferDescriptor("d_target", f32.dtype, (4,), (1,), "workspace", 64, MemSpan(pb_pool, 0, 16), source_node="d_target")
    d_ws = BufferDescriptor("d_ws", f32.dtype, (4,), (1,), "workspace", 64, MemSpan(pb_ws, 0, 16), source_node="d_ws")
    pool_plan = BufferPlan(
        memory_spaces=plan.memory_spaces,
        physical_buffers=(*plan.physical_buffers, pb_pool, pb_ws),
        buffers=(*plan.buffers, d_target, d_ws),
        functions=plan.functions,
        workspace_bytes=plan.workspace_bytes,
        rdata_bytes=plan.rdata_bytes,
        alignment=plan.alignment,
        entry_inputs=plan.entry_inputs,
        entry_outputs=plan.entry_outputs,
    )
    pool_call = PrimFunctionCall(
        "c_nested",
        "callee",
        workspaces=(PrimCallBinding("ws", "d_ws"),),
        memory_pools=(MemoryPoolFrame("workspace", "pb_pool", 0, 64),),
    )
    read_target = KernelInvoke("c_read", "k_any", arguments=(PrimCallBinding("x", "d_target"),), reads=("d_target",))
    read_ws = KernelInvoke("c_rws", "k_any", arguments=(PrimCallBinding("x", "d_ws"),), reads=("d_ws",))
    mod = SimpleNamespace(
        stage="bufferized_tir",
        entry="main",
        heterogeneous_plans=(),
        metadata={"buffer_plan": pool_plan},
        execution_functions=(ExecutionFunction("main", (), (), Sequential((pool_call, read_target, read_ws))),),
    )
    pool_accesses = invoke_accesses.invoke_physical_accesses(mod, pool_plan, "main", pool_call)
    assert any(rng.physical_id == "workspace:@main" and rng.offset == 0 and rng.nbytes == 64 for _, rng in pool_accesses)
    assert any(rng.physical_id == "workspace:@main" and rng.offset == 128 and rng.nbytes == 16 for _, rng in pool_accesses)
    assert source_call_conflicts(mod, "main", pool_call, read_target, buffer_plan=pool_plan) is True
    assert source_call_conflicts(mod, "main", pool_call, read_ws, buffer_plan=pool_plan) is True
    imm = invoke_accesses.immutable_buffer_resolver(mod, pool_plan, readonly_resources=frozenset({"d_target", "d_ws"}))
    assert imm("main", "d_target") is False
    assert imm("main", "d_ws") is False


def test_legacy_dispatch_and_malformed_leaf_bindings_fail_closed():
    # P1-3: KernelDispatch with legacy reads/writes (empty memory_effects) on both
    # KernelDefinition and one-op PrimFunction must validate fail-closed; malformed
    # formal leaf bindings and unregistered synthetic kernels (without allow_synthetic) fail closed.
    from flagmega import ir as fm

    plan = _make_plan()
    f32 = tensor_type("float32", (4,))
    legacy_dispatch = KernelDispatch(
        semantic_op="test.legacy",
        arguments=("inp",),
        outputs=("res",),
        reads=("inp",),
        writes=("res",),
        memory_effects=(),
    )
    params = (
        PrimParameter("inp", f32, PrimParameterRole.INPUT),
        PrimParameter("res", f32, PrimParameterRole.OUTPUT),
    )
    ret = Return((ReturnBinding(fm.T.value_ref("res", f32), "res"),))
    kdef = KernelDefinition("k_legacy", "cpp", params, legacy_dispatch, ret)
    pfn = PrimFunction("p_legacy", "cpp", params, Sequential((legacy_dispatch,)), ret)
    mod = SimpleNamespace(
        stage="bufferized_tir",
        entry="main",
        heterogeneous_plans=(),
        metadata={"buffer_plan": plan},
        execution_functions=(),
        kernel_callable_map={"k_legacy": kdef, "p_legacy": pfn},
    )
    for kernel_name in ("k_legacy", "p_legacy"):
        dropped = KernelInvoke(
            "c_drop", kernel_name,
            arguments=(PrimCallBinding("inp", "w"),),
            results=(PrimCallBinding("res", "out"),),
            reads=("w",),
            writes=(),
        )
        with pytest.raises(IRVerificationError, match="disagrees with declared dispatch memory effects"):
            invoke_accesses.validate_invoke_memory_effects(mod, dropped)

        malformed = KernelInvoke(
            "c_bad_leaf", kernel_name,
            arguments=(PrimCallBinding("nonexistent_leaf", "w"),),
            results=(PrimCallBinding("res", "out"),),
            reads=("w",),
            writes=("out",),
        )
        with pytest.raises(IRVerificationError, match="unknown argument ABI leaf"):
            invoke_accesses.validate_invoke_memory_effects(mod, malformed)

        valid = KernelInvoke(
            "c_ok", kernel_name,
            arguments=(PrimCallBinding("inp", "w"),),
            results=(PrimCallBinding("res", "out"),),
            reads=("w",),
            writes=("out",),
        )
        invoke_accesses.validate_invoke_memory_effects(mod, valid)

    synth = KernelInvoke("$entry", "$entry", results=(PrimCallBinding("out", "out"),), writes=("out",))
    with pytest.raises(IRVerificationError, match="unknown kernel"):
        invoke_accesses.invoke_physical_accesses(mod, plan, "main", synth)
    assert invoke_accesses.invoke_physical_accesses(mod, plan, "main", synth, allow_synthetic=True)


def test_shared_kind_function_space_preserves_distinct_physical_identities():
    # P2-2: function-scoped reusable space with kind="shared" must NOT collapse distinct
    # PhysicalBuffers onto one "<space>:@<fn>" identity.
    shared_space = MemorySpace(
        "smem", "shared", 64, 4096, AllocationStrategy.REUSE,
        AllocationPolicy.GRANULARITY_ALIGNED, MemoryAllocationScope.FUNCTION, MemorySharingScope.BLOCK,
    )
    f32 = tensor_type("float32", (4,))
    pb_a = PhysicalBuffer("smem_a", "smem", 16, 64, start=0, function="main")
    pb_b = PhysicalBuffer("smem_b", "smem", 16, 64, start=0, function="main")
    da = BufferDescriptor("a", f32.dtype, (4,), (1,), "smem", 64, MemSpan(pb_a, 0, 16), source_node="a")
    db = BufferDescriptor("b", f32.dtype, (4,), (1,), "smem", 64, MemSpan(pb_b, 0, 16), source_node="b")
    plan = BufferPlan(
        memory_spaces=(shared_space,),
        physical_buffers=(pb_a, pb_b),
        buffers=(da, db),
        functions=(),
        workspace_bytes=0,
        rdata_bytes=0,
        alignment=64,
        entry_inputs=(),
        entry_outputs=(),
    )
    assert physical_allocation_identity(plan, "main", "smem", "smem_a") == "smem_a"
    assert physical_identity(plan, "main", da) == "smem_a"
    assert physical_identity(plan, "main", db) == "smem_b"
    w_a = KernelInvoke("wa", "k", results=(PrimCallBinding("a", "a"),), writes=("a",))
    r_b = KernelInvoke("rb", "k", arguments=(PrimCallBinding("b", "b"),), reads=("b",))
    mod = SimpleNamespace(
        stage="bufferized_tir",
        entry="main",
        heterogeneous_plans=(),
        metadata={"buffer_plan": plan},
        execution_functions=(ExecutionFunction("main", (), (), Sequential((w_a, r_b))),),
    )
    assert source_call_conflicts(mod, "main", w_a, r_b, buffer_plan=plan) is False
    imm = invoke_accesses.immutable_buffer_resolver(mod, plan, readonly_resources=frozenset({"b"}))
    assert imm("main", "b") is True


def test_heterogeneous_plan_and_exchange_ranges_support_generic_slot_counts():
    from flagmega import ir as fm

    placement = ExecutionPlacement("main", "c0", "k0", "device", "impl0", projections=1)
    plan_single = HeterogeneousPlan("p1", "main", "generic.proto/v1", (placement,), slots=1)
    plan_triple = HeterogeneousPlan("p3", "main", "generic.proto/v1", (placement,), slots=3)
    assert plan_single.slots == 1 and plan_triple.slots == 3
    with pytest.raises(IRSchemaError, match="at least one slot"):
        HeterogeneousPlan("p0", "main", "generic.proto/v1", (placement,), slots=0)

    pb = PhysicalBuffer("ex_buf", "workspace", 512, 64)
    in_buf = Buffer("in0", tensor_type("float32", (16,)).dtype, MemSpan(pb, 0, 64), (16,), (1,))
    out_buf = Buffer("out0", tensor_type("float32", (16,)).dtype, MemSpan(pb, 64, 64), (16,), (1,))
    exchange = PipelineExchange("ex0", "main", "c0", 0, (in_buf,), (out_buf,), cache_line_bytes=64, slot_stride_bytes=128)
    offsets = [exchange_ranges(exchange, "publish", sequence=seq, slots=3)[0].offset for seq in (1, 2, 3, 4)]
    assert offsets == [0, 128, 256, 0]

    # P2-3: end-to-end verify_heterogeneous_programs with 3 outstanding publications:
    # accepted with slots=3, rejected with slots=1/2, and rejected when backing only fits 2 slots.
    def build_three_outstanding(slots: int, backing_bytes: int):
        vtype = tensor_type("float32", (1,))
        call = KernelInvoke("proj", "native")
        kdef = fm.T.kernel_definition(
            "native", "cpp", (PrimParameter("result", vtype, PrimParameterRole.OUTPUT),),
            fm.T.kernel_dispatch(
                semantic_op="math.add", arguments=(), outputs=("result",), writes=("result",),
                microkernel=fm.T.microkernel_selection("native.test.v1", "test", "native"),
            ),
            Return((ReturnBinding(fm.T.value_ref("result", vtype), "result"),)),
        )
        src_fn = ExecutionFunction("main", (), (), Sequential((call,)))
        sentinel = fm.IRBuilder(dialect="bufferized_tir", stage="bufferized_tir").var("unused", vtype)
        base_mod = fm.IRModule(
            "bufferized_tir", "bufferized_tir", (sentinel,), (fm.Function("main", (), ()),), "main",
            kernel_definitions=(kdef,), execution_functions=(src_fn,),
        )
        resource = fm.T.workspace_requirement(
            "stage.buf", tensor_type("uint8", (backing_bytes,)), "stage_buf", 64, fm.T.WorkspaceLifetime.FUNCTION,
        )
        hplan = HeterogeneousPlan(
            "split", "main", "generic.multi-slot/v1",
            (ExecutionPlacement("main", "proj", "native", "device", "native.test.v1", 3),),
            (resource,), host_domain="host", device_domain="device", slots=slots,
            source_hash=heterogeneous_source_hash(base_mod),
        )
        alloc = PhysicalBuffer("stage.buf", "stage_buf", backing_bytes, 64)
        exchanges, host_prep, host_fin, dev_stmts = [], [], [], []
        for idx in range(3):
            name = f"ex{idx}"
            ex = PipelineExchange(
                name, "main", "proj", idx,
                (Buffer(f"{name}.in", "uint8", MemSpan(alloc, 0, 64), (64,), (1,)),),
                (Buffer(f"{name}.out", "uint8", MemSpan(alloc, 64, 64), (64,), (1,)),),
                cache_line_bytes=64, slot_stride_bytes=128,
            )
            exchanges.append(ex)
            host_prep.extend((
                KernelPhaseInvoke(f"{name}.prepare", "proj", "prepare", idx, name, call),
                ChannelBarrier(f"{name}.publish", name, "publish", idx + 1, (), exchange_ranges(ex, "publish")),
            ))
            host_fin.extend((
                ChannelBarrier(f"{name}.observe", name, "observe", idx + 1, (), exchange_ranges(ex, "observe")),
                KernelPhaseInvoke(f"{name}.finish", "proj", "finish", idx, name, call),
                ChannelBarrier(f"{name}.reclaim", name, "reclaim", idx + 1, (), exchange_ranges(ex, "reclaim")),
            ))
            dev_stmts.extend((
                ChannelBarrier(f"{name}.acquire", name, "acquire", idx + 1, (), exchange_ranges(ex, "acquire")),
                KernelPhaseInvoke(f"{name}.execute", "proj", "execute", idx, name, call),
                ChannelBarrier(f"{name}.complete", name, "complete", idx + 1, (), exchange_ranges(ex, "complete")),
            ))
        program = HeterogeneousProgram(
            "split", "split",
            (
                WorkerFunction("main", "host", ExecutionFunction("main.host", (), (), Sequential((*host_prep, *host_fin))), 3),
                WorkerFunction("main", "device", ExecutionFunction("main.device", (), (), Sequential(tuple(dev_stmts))), 3),
            ),
            tuple(exchanges),
            HeterogeneousLaunch("main.host", "main.device"),
            HeterogeneousDrain(("main.host", "main.device")),
        )
        return fm.IRModule(
            "bufferized_tir", "bufferized_tir", (sentinel,), (fm.Function("main", (), ()),), "main",
            kernel_definitions=(kdef,), execution_functions=(src_fn,),
            heterogeneous_plans=(hplan,), heterogeneous_programs=(program,),
        )

    verify_heterogeneous_programs(build_three_outstanding(slots=3, backing_bytes=384))
    with pytest.raises(IRVerificationError, match="cycle"):
        verify_heterogeneous_programs(build_three_outstanding(slots=1, backing_bytes=384))
    with pytest.raises(IRVerificationError, match="cycle"):
        verify_heterogeneous_programs(build_three_outstanding(slots=2, backing_bytes=384))
    with pytest.raises(IRVerificationError, match="declared resource"):
        verify_heterogeneous_programs(build_three_outstanding(slots=3, backing_bytes=256))

    # Round-2 P1-2: ordered exchanges whose resolved slot ranges collide before reclaim
    # (seq 2 with stride=256 -> slot 1 = [256, 320), seq 3 with stride=128 -> slot 2 = [256, 320))
    # must be rejected fail-closed.
    colliding = build_three_outstanding(slots=3, backing_bytes=768)
    prog = colliding.heterogeneous_programs[0]
    alloc_big = PhysicalBuffer("stage.buf", "stage_buf", 768, 64)
    shifted_ex1 = PipelineExchange(
        "ex1", "main", "proj", 1,
        (Buffer("ex1.in", "uint8", MemSpan(alloc_big, 0, 64), (64,), (1,)),),
        (Buffer("ex1.out", "uint8", MemSpan(alloc_big, 64, 64), (64,), (1,)),),
        cache_line_bytes=64, slot_stride_bytes=256,
    )
    def update_ex1_ranges(worker):
        fields = tuple(
            ChannelBarrier(s.call_id, s.exchange, s.event, s.sequence, s.after, exchange_ranges(shifted_ex1, s.event))
            if isinstance(s, ChannelBarrier) and s.exchange == "ex1"
            else s
            for s in worker.function.body.fields
        )
        return WorkerFunction(
            worker.source_function, worker.domain,
            ExecutionFunction(worker.function.name, (), (), Sequential(fields)),
            worker.phase_count,
        )
    colliding_prog = HeterogeneousProgram(
        prog.name, prog.plan,
        tuple(update_ex1_ranges(w) for w in prog.functions),
        (prog.exchanges[0], shifted_ex1, prog.exchanges[2]),
        prog.launch, prog.drain,
    )
    with pytest.raises(IRVerificationError, match="reuse storage before prior reclaim"):
        verify_heterogeneous_programs(
            fm.IRModule(
                colliding.dialect, colliding.stage, colliding.nodes, colliding.functions, colliding.entry,
                kernel_definitions=colliding.kernel_definitions,
                execution_functions=colliding.execution_functions,
                heterogeneous_plans=colliding.heterogeneous_plans,
                heterogeneous_programs=(colliding_prog,),
            )
        )

    # Round-2 P1-1: verify_heterogeneous_programs validates KernelInvoke memory effects fail-closed
    # so clearing a declared write cannot hide a host/projected reorder hazard.
    vtype = tensor_type("float32", (4,))
    kdef_eff = fm.T.kernel_definition(
        "k_eff", "cpp", (PrimParameter("res", vtype, PrimParameterRole.OUTPUT),),
        fm.T.kernel_dispatch(
            semantic_op="test.eff", arguments=(), outputs=("res",), writes=("res",),
            microkernel=fm.T.microkernel_selection("eff.v1", "test", "native"),
        ),
        Return((ReturnBinding(fm.T.value_ref("res", vtype), "res"),)),
    )
    dropped_invoke = KernelInvoke("c0", "k_eff", results=(PrimCallBinding("res", "out"),), writes=())
    sentinel = fm.IRBuilder(dialect="bufferized_tir", stage="bufferized_tir").var("unused", vtype)
    dropped_mod = fm.IRModule(
        "bufferized_tir", "bufferized_tir", (sentinel,), (fm.Function("main", (), ()),), "main",
        kernel_definitions=(kdef_eff,),
        execution_functions=(ExecutionFunction("main", (), (), Sequential((dropped_invoke,))),),
        heterogeneous_plans=(
            HeterogeneousPlan(
                "p_eff", "main", "generic.eff/v1",
                (ExecutionPlacement("main", "c0", "k_eff", "host", "eff.v1", 0),),
            ),
        ),
    )
    with pytest.raises(IRVerificationError, match="disagrees with declared dispatch memory effects"):
        verify_heterogeneous_programs(dropped_mod)


def test_invoke_physical_accesses_rejects_affine_pools_and_skips_empty_spans():
    # Round-2 P2-1: affine pools cannot materialize as static upper-bound ranges, and
    # empty 0-byte accesses materialize as () rather than raising SynchronizationRange IRSchemaError.
    plan = _make_plan()
    f32 = tensor_type("float32", (2,))
    pb_aff_pool = PhysicalBuffer(
        "pb_aff_pool", "workspace", 16, 8, start=32, function="main",
        affine=AffinePlacement("t", 0, 8, 16, 0),
    )
    d_w = plan.buffer_map["w"]
    empty_desc = BufferDescriptor(
        "empty_buf", f32.dtype, (0,), (1,), "rdata", 64, MemSpan(d_w.mem_span.buffer, 8, 0), source_node="empty_buf",
    )
    ext_plan = BufferPlan(
        memory_spaces=plan.memory_spaces,
        physical_buffers=(*plan.physical_buffers, pb_aff_pool),
        buffers=(*plan.buffers, empty_desc),
        functions=plan.functions,
        workspace_bytes=plan.workspace_bytes,
        rdata_bytes=plan.rdata_bytes,
        alignment=plan.alignment,
        entry_inputs=plan.entry_inputs,
        entry_outputs=plan.entry_outputs,
    )
    mod = SimpleNamespace(stage="bufferized_tir")
    aff_pool_call = PrimFunctionCall(
        "c_aff_pool", "callee", memory_pools=(MemoryPoolFrame("workspace", "pb_aff_pool", 32, 16),),
    )
    with pytest.raises(IRVerificationError, match="requires static physical buffer spans"):
        invoke_accesses.invoke_physical_accesses(mod, ext_plan, "main", aff_pool_call)

    empty_call = PrimFunctionCall(
        "c_empty", "callee", arguments=(PrimCallBinding("arg", "empty_buf"),), reads=("empty_buf",),
    )
    assert invoke_accesses.invoke_physical_accesses(mod, ext_plan, "main", empty_call) == ()

    # Round-3 P2-1: zero-byte argument in invoke_argument_accesses fails cleanly with IRVerificationError.
    from flagmega import ir as fm

    vtype0 = tensor_type("float32", (0,))
    kdef0 = fm.T.kernel_definition(
        "k_empty", "cpp",
        (
            PrimParameter("arg", vtype0, PrimParameterRole.INPUT),
            PrimParameter("res", f32, PrimParameterRole.OUTPUT),
        ),
        fm.T.kernel_dispatch(
            semantic_op="test.empty", arguments=("arg",), outputs=("res",), reads=("arg",), writes=("res",),
            microkernel=fm.T.microkernel_selection("empty.v1", "test", "native"),
        ),
        Return((ReturnBinding(fm.T.value_ref("res", f32), "res"),)),
    )
    mod0 = SimpleNamespace(
        stage="bufferized_tir", entry="main", heterogeneous_plans=(),
        execution_functions=(), kernel_callable_map={"k_empty": kdef0},
    )
    empty_invoke = KernelInvoke(
        "c_empty_k", "k_empty",
        arguments=(PrimCallBinding("arg", "empty_buf"),),
        results=(PrimCallBinding("res", "out"),),
        reads=("empty_buf",),
        writes=("out",),
    )
    with pytest.raises(IRVerificationError, match="positive byte size"):
        invoke_accesses.invoke_argument_accesses(mod0, ext_plan, "main", empty_invoke)

    # Round-3 P2-2: static zero-stride affine view at offset 48 with 8-byte slice uses 8 bytes (not backing 64).
    pb_static_aff = PhysicalBuffer(
        "pb_static_aff", "workspace", 64, 64, start=0, function="main",
        affine=AffinePlacement("t", 0, 0, 64, 0),
    )
    view8 = BufferDescriptor(
        "view8", f32.dtype, (2,), (1,), "workspace", 64, MemSpan(pb_static_aff, 48, 8), source_node="view8",
    )
    view_plan = BufferPlan(
        memory_spaces=plan.memory_spaces,
        physical_buffers=(*plan.physical_buffers, pb_static_aff),
        buffers=(*plan.buffers, view8),
        functions=plan.functions,
        workspace_bytes=plan.workspace_bytes,
        rdata_bytes=plan.rdata_bytes,
        alignment=plan.alignment,
        entry_inputs=plan.entry_inputs,
        entry_outputs=plan.entry_outputs,
    )
    view_call = PrimFunctionCall("c_view8", "callee", arguments=(PrimCallBinding("v", "view8"),), reads=("view8",))
    (_, rng), = invoke_accesses.invoke_physical_accesses(mod, view_plan, "main", view_call)
    assert (rng.offset, rng.nbytes) == (48, 8)


def test_invoke_accesses_module_has_no_vendor_or_op_hardcoding():
    source = Path(invoke_accesses.__file__).read_text(encoding="utf-8").lower()
    for forbidden in ("k230", "canaan", "gdn_convolution", "gdn_recurrent_core"):
        assert forbidden not in source
