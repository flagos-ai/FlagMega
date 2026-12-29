# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Tiered expert-bank epoch and root-isolation verification contracts."""

from __future__ import annotations

from itertools import pairwise

from flagmega.errors import IRVerificationError
from flagmega.ir.core.graph_walk import function_nodes
from flagmega.ir.schemas.program_execution import CallInvocation, ProgramExecution, ProgramInvocation

_ALLOWED_RESOLVE = (
    {("layer_desc", "read"), ("expert_offsets", "read")},
    {("layer_desc", "read"), ("expert_offsets", "read_write")},
)
_ALLOWED_STAGE = (
    {("cold_mapped_base", "read"), ("stage_base", "write")},
    {("cold_mapped_base", "read"), ("stage_base", "write"), ("resident_base", "write")},
    {("cold_mapped_base", "read"), ("stage_base", "write"), ("resident_base", "read_write")},
)
_ALLOWED_READS = {("resident_base", "read"), ("stage_base", "read"), ("cold_mapped_base", "read")}


def _tiered_bank_order(module, nodes, fn_name: str | None = None):
    execution = module.metadata.get("kernel_program_execution")
    if execution is None:
        return {node.id: i for i, node in enumerate(nodes)}
    target_fn = module.entry if fn_name is None else fn_name
    schedule = ProgramExecution.from_data(execution)
    fn_sched = next(fn for fn in schedule.functions if fn.function == target_fn)
    step_order = {
        step.symbol: i for i, step in enumerate(fn_sched.steps) if isinstance(step, ProgramInvocation)
    }
    order = {
        program["calls"][0]: step_order[program["symbol"]]
        for program in module.metadata["kernel_program_partition"]
        if program["symbol"] in step_order and len(program["calls"]) == 1
    }
    for i, step in enumerate(fn_sched.steps):
        if isinstance(step, CallInvocation):
            order[step.call] = i
    return order


def _is_fused_moe_dispatch(dispatch) -> bool:
    if dispatch is None or dispatch.semantic_op != "builtin.fused_region":
        return False
    return (
        dispatch.semantic_attrs.get("pattern") == "routed_moe_mlp"
        or dispatch.semantic_attrs.get("fusion_kind") == "routed_nvfp4_mlp"
    )


def _verify_tiered_callee(module, plan, callee_name, resolver) -> int:
    """Verify resolve -> stage -> consumer order inside a reusable tiered-bank callee; return layer param index."""
    from flagmega.ir.tir.kernels.kernel_dispatch import kernel_dispatch_for_call

    callee_fn = module.function_map[callee_name]
    nodes = function_nodes(module, callee_fn)
    order_for = _tiered_bank_order(module, nodes, callee_name)
    values = dict(plan.function_map[callee_name].values)
    param_index = {pid: idx for idx, pid in enumerate(callee_fn.parameters)}
    layer_param_idx: int | None = None
    resolves, stages, consumers = {}, {}, {}
    for node in nodes:
        if node.op not in {"tir.call", "tir.kernel"}:
            continue
        dispatch = kernel_dispatch_for_call(module, node)
        op = None if dispatch is None else dispatch.semantic_op
        if op == "mem.bank_resolve":
            if len(values[node.id]) != 2 or len(node.inputs) != 4 or node.inputs[3] not in param_index:
                raise IRVerificationError(f"Reusable tiered bank resolve {node.id!r} requires a layer_id parameter.")
            layer_param_idx = param_index[node.inputs[3]]
            resolves[values[node.id][1]] = node.id
        elif op == "mem.bank_stage_async":
            resolve_call = resolves.get(values[node.inputs[1]][0])
            if resolve_call is None or order_for[resolve_call] >= order_for[node.id]:
                raise IRVerificationError(f"Reusable tiered bank stage {node.id!r} must follow bank_resolve.")
            stages[values[node.id][0]] = (resolve_call, node.id)
            consumers[node.id] = []
        elif op == "nn.grouped_matmul" or _is_fused_moe_dispatch(dispatch):
            stage_bufs = {a.buffer for a in resolver.accesses(callee_name, node, values) if a.storage == "stage_base"}
            stage_entry = stages.get(next(iter(stage_bufs))) if len(stage_bufs) == 1 else None
            if stage_entry is None or order_for[stage_entry[1]] >= order_for[node.id]:
                raise IRVerificationError(f"Reusable tiered bank consumer {node.id!r} must follow bank_stage_async.")
            consumers[stage_entry[1]].append(node.id)
    if layer_param_idx is None or not stages or any(not c for c in consumers.values()):
        raise IRVerificationError(f"Reusable tiered bank callee {callee_name!r} has an incomplete epoch.")
    return layer_param_idx


def _record_entry_tiered_node(module, node, accesses, values, order_for, num_layers, resolves, stages, consumers):
    from flagmega.ir.tir.kernels.kernel_dispatch import kernel_dispatch_for_call

    dispatch = kernel_dispatch_for_call(module, node)
    op = None if dispatch is None else dispatch.semantic_op
    if op not in {"mem.bank_resolve", "mem.bank_stage_async", "nn.grouped_matmul"} and not _is_fused_moe_dispatch(
        dispatch
    ):
        raise IRVerificationError(f"Only tiered bank ops may access expert storage ({node.id!r}).")
    if node.id not in order_for:
        raise IRVerificationError(f"Tiered bank op {node.id!r} requires an independent launch.")
    modes = {(storage, mode) for _, storage, mode in accesses}
    if op == "mem.bank_resolve":
        if modes not in _ALLOWED_RESOLVE or len(values[node.id]) != 2:
            raise IRVerificationError(f"Tiered bank resolve {node.id!r} differs from its read contract.")
        resolves[values[node.id][1]] = node.id
    elif op == "mem.bank_stage_async":
        layer = dispatch.semantic_attrs.get("layer_id")
        resolve_call = resolves.get(values[node.inputs[1]][0])
        if (modes not in _ALLOWED_STAGE
                or type(layer) is not int or not 0 <= layer < num_layers
                or resolve_call is None or order_for[resolve_call] >= order_for[node.id]):
            raise IRVerificationError(f"Tiered bank stage {node.id!r} differs from its staging contract.")
        stages[values[node.id][0]] = (layer, resolve_call, node.id)
        consumers[node.id] = []
    else:
        stage_bufs = {buf for buf, storage, _ in accesses if storage == "stage_base"}
        stage_entry = stages.get(next(iter(stage_bufs))) if len(stage_bufs) == 1 else None
        if not modes <= _ALLOWED_READS or stage_entry is None or order_for[stage_entry[2]] >= order_for[node.id]:
            raise IRVerificationError(f"Tiered grouped matmul {node.id!r} differs from its read contract.")
        consumers[stage_entry[2]].append(node.id)


def _resolve_scalar_int_const(node_map, node_id: str) -> int | None:
    cur = node_map.get(node_id)
    while (
        cur is not None
        and cur.op in {"distributed.sharded_view", "distributed.reshard", "tir.buffer_view", "tir.reshard", "tir.view"}
        and len(cur.inputs) == 1
    ):
        cur = node_map.get(cur.inputs[0])
    if cur is not None and cur.op in {"builtin.scalar_const", "tir.scalar_const"}:
        val = cur.attrs.get("value")
        if type(val) is int:
            return val
    return None


def tiered_bank_epochs(module, plan, resolver):
    """Prove strict root isolation and stage_base reuse ordering for tiered_banks."""
    entry_fn = module.function_map[module.entry]
    nodes = function_nodes(module, entry_fn)
    order_for = _tiered_bank_order(module, nodes)
    roots = plan.expert_bank.roots
    num_layers = plan.expert_bank.nvfp4.num_layers
    values = dict(plan.function_map[module.entry].values)
    resolves, stages, consumers = {}, {}, {}
    verified_callees: dict[str, int] = {}
    call_epochs: list[tuple[int, str, str, str, str]] = []

    for node in nodes:
        if node.op not in {"tir.call", "tir.kernel", "builtin.call", "control.for"}:
            continue
        accesses = {
            (a.buffer, a.storage, a.mode)
            for a in resolver.accesses(module.entry, node, values)
            if a.storage in roots
        }
        if not accesses:
            continue
        callee_name = node.attrs.get("callee")
        if callee_name in module.function_map:
            if callee_name not in verified_callees:
                verified_callees[callee_name] = _verify_tiered_callee(module, plan, callee_name, resolver)
            layer = _resolve_scalar_int_const(module.node_map, node.inputs[verified_callees[callee_name]])
            if type(layer) is not int or not 0 <= layer < num_layers or node.id not in order_for:
                raise IRVerificationError(f"Tiered bank call {node.id!r} requires a valid layer_id constant.")
            call_epochs.append((layer, node.id, node.id, node.id, node.id))
            continue
        _record_entry_tiered_node(
            module, node, accesses, values, order_for, num_layers, resolves, stages, consumers,
        )

    if call_epochs and not stages:
        ordered_calls = sorted(call_epochs, key=lambda item: order_for[item[2]])
        for prev, nxt in pairwise(ordered_calls):
            if order_for[prev[4]] >= order_for[nxt[2]]:
                raise IRVerificationError("Tiered bank call reuse requires prior call completion.")
        return tuple(ordered_calls)
    if not stages:
        raise IRVerificationError("Tiered expert bank requires at least one verified staging epoch.")
    ordered = sorted(stages.values(), key=lambda item: order_for[item[2]])
    epochs = []
    for layer, resolve_call, stage_call in ordered:
        users = sorted(consumers[stage_call], key=order_for.__getitem__)
        if not users:
            raise IRVerificationError(f"Tiered bank stage {stage_call!r} has no grouped_matmul consumer.")
        epochs.append((layer, resolve_call, stage_call, users[0], users[-1]))
    for prev, nxt in pairwise(epochs):
        if order_for[prev[4]] >= order_for[nxt[2]]:
            raise IRVerificationError("Tiered bank stage_base reuse requires prior grouped_matmul completion.")
    return tuple(epochs)
