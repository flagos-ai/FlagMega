# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Conservative MetaX C550 block-local region grouping backed by physical effect proofs.

Merges adjacent ordinary programs only when reconstructed physical accesses,
BufferPlan spans/aliases, distributed owner maps, per-call frames, and
memory synchronization events all prove a strictly CTA-local dependency with
no cross-CTA hazard, no WAW/alias mismatch, and no unproved owner remap.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import replace
from typing import Any

from flagmega.codegen.triton.package_plan import plain_package_value as _plain
from flagmega.codegen.triton.tir_package import describe_tir_package
from flagmega.ir import verify_buffer_plan, verify_module
from flagmega.ir.bufferization.plan import BufferPlan
from itertools import product
from math import prod

from flagmega.ir.local_shard import local_shard_descriptor
from flagmega.ir.memory_effect import MemoryAccessMode
from flagmega.ir.program_execution import (
    FunctionProgramExecution,
    ProgramExecution,
    ProgramInvocation,
)
from flagmega.passes.tir.bufferize.call_accesses import CallAccessResolver
from flagmega.passes.tir.bufferize.synchronization import (
    _conflicts,
    _hazard_requirement,
    _node_accesses,
    plan_memory_synchronization,
)

# Lowering support whitelist; presence here is necessary for rendering, never
# sufficient to prove that a synchronization edge is block-local.
DEFAULT_ORDINARY_VARIANTS: frozenset[tuple[str, str]] = frozenset({
    ("dense_matmul", "packed_k_major_gemv"),
    ("elementwise", "add"),
    ("norm_stats", "local"),
})

_UNSUPPORTED_REMAP_KEYS = (
    "sparse_owner_projection",
    "execution_mesh",
    "tasks_per_owner",
    "launch_recipe",
)


def _signature_rows(package_desc: dict[str, Any], symbol: str) -> list[dict[str, Any]]:
    return [row for row in package_desc["kernels"] if row["entry_symbol"] == symbol]


def _check_physical_rows(pairs: list[tuple[dict[str, Any], dict[str, Any]]]) -> str | None:
    for left_row, right_row in pairs:
        for key in ("call_path", "argument_bindings", "grid", "num_warps"):
            if left_row[key] != right_row[key]:
                return "layer binding / grid / warp drift"
    return None


def _is_eligible_calls(
    module,
    call_ids: tuple[str, ...],
    allowed_variants: frozenset[tuple[str, str]],
) -> bool:
    for call_id in call_ids:
        node = module.node_map.get(call_id)
        if node is None or node.op != "tir.call":
            return False
        callee = module.kernel_callable_map.get(node.attrs.get("callee"))
        microkernel = getattr(getattr(callee, "dispatch", None), "microkernel", None)
        if microkernel is None:
            return False
        if (microkernel.family, microkernel.variant) not in allowed_variants:
            return False
        if microkernel.facts.get("internal_grid_barriers", 0):
            return False
        if microkernel.transfer_pipeline is not None:
            return False
        if set(microkernel.requires) & {"grid_sync", "cooperative_grid"}:
            return False
    return True


def _same_physical_waw(left, right) -> bool:
    return (
        left.physical_id == right.physical_id
        and left.storage == right.storage
        and left.offset < right.offset + right.nbytes
        and right.offset < left.offset + left.nbytes
        and bool(left.effect.physical_mode & right.effect.physical_mode & MemoryAccessMode.WRITE)
    )


def _transparent_read_view(plan, producer, consumer):
    """Prove identity of each owner's dense bytes through direct lane unpacking.

    This accepts no actual conversion: the downstream computation and its
    casts remain in the IR. In particular, equal aggregate byte spans do not
    license slicing, transposing owners, changing scalar types or duplicating
    partial owners.
    """
    src, view = (plan.buffer_map[a.buffer] for a in (producer, consumer))
    if (producer.effect.physical_mode != MemoryAccessMode.WRITE
            or consumer.effect.physical_mode != MemoryAccessMode.READ
            or src.alias is not None or view.alias is None or view.alias.kind != 'view'
            or view.alias.source != src.id or view.role != 'vector_reinterpret'
            or src.storage != view.storage or src.function != view.function
            or src.mem_span != view.mem_span or producer.physical_id != consumer.physical_id
            or src.distributed_backing_type is not None or view.distributed_backing_type is not None
            or src.offset_bindings or view.offset_bindings
            or producer.offset != consumer.offset or producer.nbytes != consumer.nbytes
            or producer.owner_stride_bytes != consumer.owner_stride_bytes
            or producer.owner_stride_bytes <= 0):
        return None
    from flagmega.ir.model import VectorType

    lt, rt = src.distributed_type, view.distributed_type
    if (lt is None or rt is None or lt.placement != rt.placement
            or any(x.partial is not None or x.exclusive is not None for x in (lt, rt))
            or any(level != 'b' for level in lt.placement.hierarchy_levels)
            or lt.tensor.layout != rt.tensor.layout or lt.tensor.layout.tag != 'dense'
            or not isinstance(src.dtype, VectorType) or len(src.dtype.lanes) != 1
            or src.dtype.elem_type != view.dtype or len(src.shape) != 2 or len(view.shape) != 2
            or src.shape[0] != 1 or view.shape[0] != 1):
        return None
    lanes, = src.dtype.lanes
    if (view.shape[1] != src.shape[1] * lanes or src.strides[-1] != 1 or view.strides[-1] != 1
            or producer.nbytes != prod(lt.placement.hierarchy) * producer.owner_stride_bytes
            or any(a.distributed_storage_kind.value != 'compact_per_owner' for a in (producer, consumer))):
        return None
    intervals = []
    for co in product(*(range(x) for x in lt.placement.hierarchy)):
        left, right = (local_shard_descriptor(dt, co) for dt in (lt, rt))
        slices = [desc.axes[-1].local_slice for desc in (left, right)]
        if (any(s is None or s.step != 1 for s in slices)
                or any(d.local_capacity_shape != d.active_shape for d in (left, right))):
            return None
        a, b = slices
        if (b.start != a.start * lanes or b.stop != a.stop * lanes or b.stop <= b.start
                or (b.stop - b.start) * view.dtype.itemsize != producer.owner_stride_bytes):
            return None
        # Full assignable intervals, in physical worker order, no duplicates.
        intervals.append((b.start, b.stop))
    if (not intervals or intervals[0][0] != 0 or intervals[-1][1] != view.shape[1]
            or any(a[1] != b[0] for a, b in zip(intervals, intervals[1:]))):
        return None
    return dict(lanes=lanes, owners=len(intervals), owner_scalar_intervals=intervals)


def _check_instantiated_frames(
    module,
    buffer_plan: BufferPlan,
    resolver: CallAccessResolver,
    rows: list[dict[str, Any]],
    pairs: list[dict[str, Any]],
    access_pairs,
) -> str | None:
    # Formal roots may collapse at a caller. Check even pairs that were
    # disjoint in the callee and reject any newly conflicting physical bytes.
    for row in rows:
        path = row['call_path']
        if not path:
            continue
        if len(path) != 1 or path[0] not in buffer_plan.call_map:
            return 'unhandled caller frame'
        call = module.node_map[path[0]]
        caller = buffer_plan.call_map[path[0]].caller
        instantiated = {}
        for x, y in access_pairs:
            if _conflicts(x, y) or _same_physical_waw(x, y):
                continue
            for a in (x, y):
                if id(a) not in instantiated:
                    instantiated[id(a)], = resolver.instantiate(caller, call, (a,))
            xx, yy = (instantiated[id(a)] for a in (x, y))
            if _conflicts(xx, yy) or _same_physical_waw(xx, yy):
                return 'new physical conflict in caller frame'
    for pair in pairs:
        prior, after = pair["_access"]
        frames = []
        for row in rows:
            call_path = row["call_path"]
            if not call_path:
                frames.append([prior.physical_id, prior.offset, after.offset, prior.nbytes])
                continue
            if len(call_path) != 1 or call_path[0] not in buffer_plan.call_map:
                return "unhandled caller frame"
            call_node = module.node_map[call_path[0]]
            caller_name = buffer_plan.call_map[call_path[0]].caller
            (inst_left,) = resolver.instantiate(caller_name, call_node, (prior,))
            (inst_right,) = resolver.instantiate(caller_name, call_node, (after,))
            if (inst_left.physical_id, inst_left.offset, inst_left.nbytes) != (
                inst_right.physical_id,
                inst_right.offset,
                inst_right.nbytes,
            ):
                return "instantiated frame views or aliases differ"
            frames.append([inst_left.physical_id, inst_left.offset, inst_right.offset, inst_left.nbytes])
        pair["frames"] = frames
    return None


def group_block_local_regions(
    module,
    *,
    enabled: bool = False,
    return_trace: bool = False,
    add_mul_only: bool = False,
):
    """Conservatively merge adjacent ordinary C550 programs across proven block-local edges.

    Parameters
    ----------
    module:
        Verified ``bufferized_tir`` IRModule carrying ``buffer_plan``,
        ``memory_synchronization``, ``kernel_program_partition``,
        ``kernel_program_execution``, and ``codegen_package_plan``.
    enabled:
        Opt-in switch. When ``False`` (default), returns ``module`` unchanged
        (or ``(module, [])`` when ``return_trace=True``).
    return_trace:
        When ``True``, returns ``(updated_module, trace)`` where ``trace``
        records every evaluated adjacent program pair and its acceptance or
        refusal reason.
    """
    if not enabled:
        return (module, []) if return_trace else module

    verify_module(module, expected_stage="bufferized_tir")
    verify_buffer_plan(module)

    if module.metadata.get("floating_point_contract") != "strict":
        raise ValueError("group_block_local_regions requires strict floating_point_contract")

    for required_key in (
        "kernel_program_partition",
        "kernel_program_execution",
        "memory_synchronization",
        "codegen_package_plan",
    ):
        if required_key not in module.metadata:
            raise ValueError(f"Missing required {required_key} metadata")

    variants = (frozenset({("elementwise", "add"), ("elementwise", "mul")})
                if add_mul_only else DEFAULT_ORDINARY_VARIANTS)
    buffer_plan = BufferPlan.from_data(module.metadata["buffer_plan"])

    # Always require full per-invocation physical bindings, grid, warp, and frame proofs.
    package_desc = describe_tir_package(module, specialize_readonly_layout=True)
    if package_desc.get("platform") != "metax" or package_desc.get("target_architecture") != "c550":
        raise ValueError("group_block_local_regions requires metax c550 target package")
    if not all(
        row["invocation_kind"] == "program" and not row["requires_grid_wide_sync"]
        for row in package_desc["kernels"]
    ):
        raise ValueError("group_block_local_regions requires ordinary program schedule")
    programs_by_symbol = {p["symbol"]: p for p in package_desc["programs"]}

    # Never trust caller-supplied synchronization scopes: reconstruct from
    # actual BufferPlan and physical accesses and reject forged/stale tables.
    source_sync = _plain(module.metadata["memory_synchronization"])
    reconstructed_sync = _plain(plan_memory_synchronization(module, buffer_plan).to_data())
    if reconstructed_sync["events"] != source_sync.get("events"):
        raise ValueError("Stale or forged memory_synchronization event table")
    events = reconstructed_sync["events"]

    requests = {p["symbol"]: dict(p) for p in module.metadata["kernel_program_partition"]}
    execution = ProgramExecution.from_data(module.metadata["kernel_program_execution"])
    uses = Counter(
        step.symbol
        for fn in execution.functions
        for step in fn.steps
        if isinstance(step, ProgramInvocation)
    )
    if set(uses) != set(requests) or any(count != 1 for count in uses.values()):
        raise ValueError("Ambiguous or unreferenced program instances in kernel_program_execution")

    resolver = CallAccessResolver(module, buffer_plan, _node_accesses)
    trace: list[dict[str, Any]] = []
    updated_functions: list[FunctionProgramExecution] = []
    merged_count = 0
    enlarged = set()

    for fn_exec in execution.functions:
        fn_name = fn_exec.function
        fn_bindings = dict(buffer_plan.function_map[fn_name].values)

        def _accesses(call_id: str):
            return resolver.accesses(fn_name, module.node_map[call_id], fn_bindings)

        def evaluate(sym_l, sym_r, calls_l, calls_r):
            req_l, req_r = requests[sym_l], requests[sym_r]
            pairs: list[dict[str, Any]] = []
            refusal: str | None = None

            matching_events = [
                ev
                for ev in events
                if ev["function"] == fn_name and ev["after"] in calls_l and ev["before"] in calls_r
            ]
            for u in calls_l:
                for v in calls_r:
                    for acc_x in _accesses(u):
                        for acc_y in _accesses(v):
                            waw = _same_physical_waw(acc_x, acc_y)
                            if not (_conflicts(acc_x, acc_y) or waw):
                                continue
                            scope_kind = _hazard_requirement(acc_x, acc_y)[0]
                            buf_x = buffer_plan.buffer_map[acc_x.buffer]
                            buf_y = buffer_plan.buffer_map[acc_y.buffer]
                            pairs.append({
                                "producer": u,
                                "consumer": v,
                                "root": acc_x.physical_id,
                                "left": [acc_x.offset, acc_x.nbytes, acc_x.mode],
                                "right": [acc_y.offset, acc_y.nbytes, acc_y.mode],
                                "scope": scope_kind,
                                "buffers": [acc_x.buffer, acc_y.buffer],
                                "_access": (acc_x, acc_y),
                            })
                            if waw:
                                refusal = refusal or "write-after-write physical hazard"
                            if scope_kind != "block":
                                refusal = refusal or "cross block or unknown physical effect"
                            if (
                                acc_x.buffer != acc_y.buffer
                                or buf_x.alias is not None
                                or buf_y.alias is not None
                                or acc_x.distributed_type != acc_y.distributed_type
                                or acc_x.offset != acc_y.offset
                                or acc_x.nbytes != acc_y.nbytes
                            ):
                                certificate = _transparent_read_view(buffer_plan, acc_x, acc_y)
                                if certificate is None:
                                    refusal = refusal or "view/alias/owner mismatch"
                                else:
                                    pairs[-1]['transparent_read_view'] = certificate

            if refusal is None:
                if req_l.get("function") != fn_name or req_r.get("function") != fn_name:
                    refusal = "function mismatch"
                elif req_l.get("num_warps") != req_r.get("num_warps"):
                    refusal = "num_warps mismatch"
                elif any(ev["scope"] != "block" for ev in matching_events):
                    refusal = "published grid boundary retained"
                elif not pairs:
                    refusal = "no nonvacuous internal block dependency"
                elif any(
                    ev["function"] == fn_name
                    and ev["before"] in calls_r
                    and ev["after"] not in (*calls_l, *calls_r)
                    and ev["scope"] != "block"
                    for ev in events
                ):
                    refusal = "external nonlocal incoming dependency"
                elif any(k in req_l or k in req_r for k in _UNSUPPORTED_REMAP_KEYS):
                    refusal = "explicit owner remap not implemented"
                elif sym_l not in programs_by_symbol or sym_r not in programs_by_symbol:
                    refusal = "split invocation cannot be merged by this renderer"
                else:
                    rows_l = _signature_rows(package_desc, sym_l)
                    rows_r = _signature_rows(package_desc, sym_r)
                    if not rows_l or len(rows_l) != len(rows_r):
                        refusal = "region invocation count drift"
                    else:
                        refusal = _check_physical_rows(list(zip(rows_l, rows_r, strict=True)))
                        if refusal is None:
                            refusal = _check_instantiated_frames(
                                module, buffer_plan, resolver, rows_l, pairs,
                                tuple((x, y) for u in calls_l for v in calls_r
                                      for x in _accesses(u) for y in _accesses(v)),
                            )
                if refusal is None and not _is_eligible_calls(module, (*calls_l, *calls_r), variants):
                    refusal = "local bytes proven but renderer capability absent"

            for pair in pairs:
                pair.pop("_access", None)
            result = {
                "function": fn_name,
                "left": sym_l,
                "right": sym_r,
                "reason": refusal,
                "pairs": pairs,
            }
            trace.append(result)
            return refusal is None

        new_steps = []
        idx = 0
        while idx < len(fn_exec.steps):
            step = fn_exec.steps[idx]
            if isinstance(step, ProgramInvocation):
                members = tuple(requests[step.symbol]['calls'])
                while idx + 1 < len(fn_exec.steps):
                    nxt = fn_exec.steps[idx + 1]
                    if not isinstance(nxt, ProgramInvocation):
                        break
                    calls = tuple(requests[nxt.symbol]['calls'])
                    # Re-evaluate the entire enlarged region at every boundary.
                    # In particular A→C physical reuse may invalidate A→B→C.
                    if not evaluate(step.symbol, nxt.symbol, members, calls):
                        break
                    members += calls
                    del requests[nxt.symbol]
                    merged_count += 1
                    enlarged.add(step.symbol)
                    idx += 1
                requests[step.symbol]['calls'] = members
            new_steps.append(step)
            idx += 1
        updated_functions.append(FunctionProgramExecution(fn_name, tuple(new_steps)))

    if not merged_count:
        return (module, trace) if return_trace else module

    new_partition = tuple(requests.values())
    new_meta = {
        **module.metadata,
        "kernel_program_partition": new_partition,
        "kernel_program_execution": ProgramExecution(
            execution.entry, tuple(updated_functions)
        ).to_data(),
    }
    if "codegen_package_plan" in module.metadata:
        new_meta["codegen_package_plan"] = {
            **module.metadata["codegen_package_plan"],
            "programs": new_partition,
        }
    updated = verify_module(replace(module, metadata=new_meta))
    rendered = describe_tir_package(updated, specialize_readonly_layout=True)
    rendered_by_symbol = {p['symbol']: p for p in rendered['programs']}
    for req in new_partition:
        calls = tuple(req['calls'])
        if req['symbol'] not in enlarged:
            continue
        schedule = rendered_by_symbol[req['symbol']]['entry_events']
        sequence = [(ev['kind'], ev.get('call') if ev['kind'] == 'tir.kernel_call' else ev.get('scope'))
                    for ev in schedule]
        required = [('tir.kernel_call', calls[0])]
        for call in calls[1:]:
            required.extend((('barrier', 'block'), ('tir.kernel_call', call)))
        if sequence != required:
            raise ValueError('Merged C550 region did not materialize each internal block barrier')
    return (updated, trace) if return_trace else updated
