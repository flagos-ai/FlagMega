# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Model-agnostic heterogeneous transfer and staging-slot orchestration planner.

Translates explicit ``mem.copy`` / ``mem.gather`` / ``mem.scatter`` (and
bridged ``mem.bank_stage_async``) IR nodes plus ``StreamSchedule`` into typed
``TransferInvocation`` / ``HostActionInvocation`` / ``GraphCaptureRegion``
orchestration plans and ping-pong staging slot contracts.

Dynamic indirect gathers split the execution into a pre-routing region, a
between-launch host resolution action (``resolve_indirect_transfer``), and a
post-gather graph region so explicit device graphs can update memcpy addresses
via ``cuGraphExecNodeSetParams`` before launching the downstream region.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace

from flagmega.errors import IRSchemaError
from flagmega.ir import IRModule, verify_module
from flagmega.ir.core.graph_walk import function_nodes
from flagmega.ir.core.model import type_device_domain
from flagmega.ir.ops.cost import tensor_nbytes
from flagmega.ir.schemas.heterogeneous_topology import module_heterogeneous_topology
from flagmega.ir.schemas.program_execution import (
    FunctionProgramExecution,
    GraphCaptureRegion,
    HostActionInvocation,
    ProgramExecution,
    ProgramInvocation,
    TransferInvocation,
    verify_execution_dag,
)
from flagmega.ir.schemas.program_order import module_stream_schedule
from flagmega.ir.types import QuantizedTensorType

TRANSFER_PLAN_SCHEMA = "flagmega.transfer-plan/v1"
TRANSFER_PLAN_KEY = "transfer_plan"
_TRANSFER_OPS = frozenset({"mem.copy", "mem.gather", "mem.scatter", "mem.bank_stage_async"})
_NON_EXECUTABLE_OPS = frozenset({
    "builtin.var", "builtin.weight", "builtin.const", "builtin.const_asset",
    "builtin.scalar_const", "builtin.splat_const", "builtin.get_item",
    "builtin.tuple", "tir.buffer_view", "tir.buffer",
})


@dataclass(frozen=True)
class StagingSlotContract:
    """Declared ping-pong staging slots on ``device_domain`` for one transfer node."""

    transfer_node_id: str
    device_domain: str
    memory_space: str
    slot_count: int
    slot_bytes: int | None
    indirect: bool = False

    def __post_init__(self) -> None:
        if not self.transfer_node_id or not self.device_domain or not self.memory_space:
            raise IRSchemaError("StagingSlotContract requires non-empty identifiers.")
        if type(self.slot_count) is not int or self.slot_count < 1:
            raise IRSchemaError("StagingSlotContract.slot_count must be a positive int.")
        if self.slot_bytes is not None and (type(self.slot_bytes) is not int or self.slot_bytes < 0):
            raise IRSchemaError("StagingSlotContract.slot_bytes must be a non-negative int or None.")

    def to_data(self) -> dict[str, object]:
        return {
            "transfer_node_id": self.transfer_node_id,
            "device_domain": self.device_domain,
            "memory_space": self.memory_space,
            "slot_count": self.slot_count,
            "slot_bytes": self.slot_bytes,
            "indirect": self.indirect,
        }

    @classmethod
    def from_data(cls, data: Mapping[str, object]) -> StagingSlotContract:
        raw_bytes = data.get("slot_bytes")
        return cls(
            transfer_node_id=str(data["transfer_node_id"]),
            device_domain=str(data["device_domain"]),
            memory_space=str(data["memory_space"]),
            slot_count=int(data["slot_count"]),
            slot_bytes=None if raw_bytes is None else int(raw_bytes),
            indirect=bool(data.get("indirect", False)),
        )


def _node_nbytes(value_type, attrs: Mapping[str, object]) -> int | None:
    if isinstance(value_type, QuantizedTensorType):
        if any(not d.is_fixed for d in value_type.shape):
            return None
        elements = 1
        for d in value_type.shape:
            elements *= int(d.fixed_value)
        blocks = (elements + value_type.encoding.block_elements - 1) // value_type.encoding.block_elements
        return blocks * value_type.encoding.block_bytes
    nbytes = tensor_nbytes(value_type)
    if nbytes is not None:
        return int(nbytes)
    stage_bytes = attrs.get("stage_bytes")
    return int(stage_bytes) if type(stage_bytes) is int and stage_bytes >= 0 else None


def _copy_kind_from_topology(topology, src_domain: str, dst_domain: str) -> str | None:
    if topology is None:
        return None
    src_ep = topology.device_map.get(src_domain)
    dst_ep = topology.device_map.get(dst_domain)
    if src_ep is None or dst_ep is None:
        return None
    if src_ep.is_host and not dst_ep.is_host:
        return "h2d"
    if not src_ep.is_host and dst_ep.is_host:
        return "d2h"
    if src_ep.is_host and dst_ep.is_host:
        return "h2h"
    return "d2d"


def _resolve_step_deps(
    module: IRModule,
    node_owner: Mapping[str, str],
    input_ids: tuple[str, ...],
    extra_deps: tuple[str, ...] = (),
) -> tuple[str, ...]:
    found: list[str] = []
    seen: set[str] = set()
    for dep in extra_deps:
        owner = node_owner.get(dep)
        if owner is not None and owner not in seen:
            seen.add(owner)
            found.append(owner)
    stack = list(reversed(input_ids))
    visited: set[str] = set()
    while stack:
        nid = stack.pop()
        if nid in visited or nid not in module.node_map:
            continue
        visited.add(nid)
        owner = node_owner.get(nid)
        if owner is not None:
            if owner not in seen:
                seen.add(owner)
                found.append(owner)
        else:
            stack.extend(reversed(module.node_map[nid].inputs))
    return tuple(found)


def _build_transfer_spec(module: IRModule, node, binding, node_owner, default_domain: str, topology):
    stream_index = 0 if binding is None else binding.stream_index
    base_deps = _resolve_step_deps(module, node_owner, node.inputs, () if binding is None else binding.depends_on)
    dst_space = str(node.attrs.get("dst_memory_space") or "staging")

    if node.op == "mem.scatter":
        table_id, indices_id, values_id = node.inputs[0], node.inputs[1], node.inputs[2]
        src_domain = type_device_domain(module.node_map[values_id].type) or default_domain
        dst_domain = type_device_domain(module.node_map[table_id].type) or default_domain
        nbytes = _node_nbytes(module.node_map[values_id].type, node.attrs)
        transfer = TransferInvocation(
            name=node.id,
            src_device_domain=src_domain,
            dst_device_domain=dst_domain,
            src_buffer=values_id,
            dst_buffer=table_id,
            nbytes=nbytes,
            indirect_indices_buffer=indices_id,
            axis=int(node.attrs.get("axis", 0)),
            prefetch_depth=1,
            stream_index=stream_index,
            depends_on=base_deps,
            transfer_kind="scatter",
            copy_kind=_copy_kind_from_topology(topology, src_domain, dst_domain),
        )
        contract = StagingSlotContract(node.id, dst_domain, dst_space, 1, nbytes, indirect=True)
        return transfer, contract, dst_domain, True

    if node.op == "mem.bank_stage_async":
        src_id, miss_id = node.inputs[0], node.inputs[1]
        extra = tuple(node.inputs[2:])
        src_domain = type_device_domain(module.node_map[src_id].type) or default_domain
        dst_domain = type_device_domain(node.type) or (binding.device_domain if binding else default_domain)
        nbytes = _node_nbytes(node.type, node.attrs)
        transfer = TransferInvocation(
            name=node.id,
            src_device_domain=src_domain,
            dst_device_domain=dst_domain,
            src_buffer=src_id,
            dst_buffer=node.id,
            nbytes=nbytes,
            indirect_indices_buffer=miss_id,
            prefetch_depth=2,
            stream_index=stream_index,
            depends_on=base_deps,
            transfer_kind="bank_stage",
            copy_kind=_copy_kind_from_topology(topology, src_domain, dst_domain),
            extra_inputs=extra,
        )
        contract = StagingSlotContract(node.id, dst_domain, dst_space, 2, nbytes, indirect=True)
        return transfer, contract, dst_domain, True

    src_id = node.inputs[0]
    src_domain = type_device_domain(module.node_map[src_id].type) or default_domain
    dst_domain = (
        str(node.attrs["dst_device_domain"])
        if node.attrs.get("dst_device_domain") is not None
        else (type_device_domain(node.type) or (binding.device_domain if binding else default_domain))
    )
    nbytes = _node_nbytes(node.type, node.attrs)
    is_gather = node.op == "mem.gather"
    indices_id = node.inputs[1] if is_gather else None
    prefetch_depth = int(node.attrs.get("prefetch_depth", 2 if is_gather else 1))
    transfer = TransferInvocation(
        name=node.id,
        src_device_domain=src_domain,
        dst_device_domain=dst_domain,
        src_buffer=src_id,
        dst_buffer=node.id,
        nbytes=nbytes,
        indirect_indices_buffer=indices_id,
        axis=int(node.attrs.get("axis", 0)),
        prefetch_depth=prefetch_depth,
        stream_index=stream_index,
        depends_on=base_deps,
        transfer_kind="gather" if is_gather else "copy",
        copy_kind=_copy_kind_from_topology(topology, src_domain, dst_domain),
    )
    contract = StagingSlotContract(node.id, dst_domain, dst_space, prefetch_depth, nbytes, indirect=is_gather)
    return transfer, contract, dst_domain, is_gather


def _flush_region(
    fn_steps: list,
    pending: list,
    region_domain: str | None,
    entry_name: str,
    capture_mode: str,
) -> None:
    if not pending:
        return
    assert region_domain is not None
    idx = sum(1 for item in fn_steps if isinstance(item, GraphCaptureRegion))
    fn_steps.append(
        GraphCaptureRegion(
            name=f"{entry_name}_graph_{idx}",
            device_domain=region_domain,
            steps=tuple(pending),
            capture_mode=capture_mode,
        )
    )
    pending.clear()


def _is_host_domain(topology, domain: str) -> bool:
    if topology is not None and domain in topology.device_map:
        return topology.device_map[domain].is_host
    return False


def plan_heterogeneous_execution(
    module: IRModule,
    *,
    capture_mode: str = "explicit_graph",
    default_domain: str = "default",
) -> tuple[ProgramExecution, tuple[StagingSlotContract, ...]]:
    """Synthesize a verified heterogeneous ``ProgramExecution`` partitioned by device domain."""
    entry = module.function_map[module.entry]
    nodes = function_nodes(module, entry)
    schedule = module_stream_schedule(module)
    topology = module_heterogeneous_topology(module)
    entry_map = {} if schedule is None else schedule.entry_map
    partition = module.metadata.get("kernel_program_partition") or ()
    call_to_program: dict[str, dict[str, object]] = {
        call: prog for prog in partition for call in prog.get("calls", ())
    }

    fn_steps: list[ProgramInvocation | TransferInvocation | HostActionInvocation | GraphCaptureRegion] = []
    pending: list[ProgramInvocation | TransferInvocation | HostActionInvocation] = []
    pending_domain: str | None = None
    emitted_programs: set[str] = set()
    node_owner: dict[str, str] = {}
    staging_contracts: list[StagingSlotContract] = []

    def _append_to_region(step, domain: str) -> None:
        nonlocal pending_domain
        if _is_host_domain(topology, domain):
            _flush_region(fn_steps, pending, pending_domain, module.entry, capture_mode)
            pending_domain = None
            fn_steps.append(step)
            return
        if pending and pending_domain != domain:
            _flush_region(fn_steps, pending, pending_domain, module.entry, capture_mode)
        pending_domain = domain
        pending.append(step)

    for node in nodes:
        binding = entry_map.get(node.id)
        if node.op in _TRANSFER_OPS:
            transfer, contract, dst_domain, is_indirect = _build_transfer_spec(
                module, node, binding, node_owner, default_domain, topology,
            )
            staging_contracts.append(contract)
            region_domain = (
                transfer.src_device_domain
                if _is_host_domain(topology, dst_domain) and not _is_host_domain(topology, transfer.src_device_domain)
                else dst_domain
            )
            if is_indirect and transfer.indirect_indices_buffer is not None:
                # Split pre-routing work from the downstream graph so the host
                # can resolve dynamic indices and call update_memcpy_node BEFORE
                # launching the downstream explicit graph.
                _flush_region(fn_steps, pending, pending_domain, module.entry, capture_mode)
                pending_domain = None
                host_step_name = f"{node.id}__resolve_indices"
                fn_steps.append(
                    HostActionInvocation(
                        name=host_step_name,
                        action_kind="resolve_indirect_transfer",
                        inputs=(transfer.indirect_indices_buffer,),
                        outputs=(node.id,),
                        depends_on=transfer.depends_on,
                    )
                )
                transfer = replace(transfer, depends_on=(host_step_name,))
            _append_to_region(transfer, region_domain)
            node_owner[node.id] = node.id
            continue

        if node.id in call_to_program:
            prog = call_to_program[node.id]
            symbol = str(prog["symbol"])
            if symbol in emitted_programs:
                node_owner[node.id] = symbol
                continue
            emitted_programs.add(symbol)
            domain = type_device_domain(node.type) or (binding.device_domain if binding else default_domain)
            prog_deps = list(prog.get("depends_on", ()))
            extra = () if binding is None else binding.depends_on
            for dep in _resolve_step_deps(module, node_owner, node.inputs, extra):
                if dep != symbol and dep not in prog_deps:
                    prog_deps.append(dep)
            _append_to_region(
                ProgramInvocation(
                    symbol=symbol,
                    device_domain=domain,
                    queue_kind=None if binding is None else binding.queue_kind.value,
                    stream_index=None if binding is None else binding.stream_index,
                    depends_on=tuple(prog_deps),
                ),
                domain,
            )
            for call_id in prog["calls"]:
                node_owner[call_id] = symbol
            continue

        if node.op not in _NON_EXECUTABLE_OPS:
            domain = type_device_domain(node.type) or (binding.device_domain if binding else default_domain)
            deps = _resolve_step_deps(module, node_owner, node.inputs, () if binding is None else binding.depends_on)
            _append_to_region(
                ProgramInvocation(
                    symbol=node.id,
                    device_domain=domain,
                    queue_kind=None if binding is None else binding.queue_kind.value,
                    stream_index=None if binding is None else binding.stream_index,
                    depends_on=deps,
                ),
                domain,
            )
            node_owner[node.id] = node.id

    _flush_region(fn_steps, pending, pending_domain, module.entry, capture_mode)
    execution = ProgramExecution(
        entry=module.entry,
        functions=(FunctionProgramExecution(module.entry, tuple(fn_steps)),),
    )
    verify_execution_dag(execution, valid_buffers=set(module.node_map))
    return execution, tuple(staging_contracts)


def plan_transfers(
    module: IRModule,
    *,
    capture_mode: str = "explicit_graph",
    default_domain: str = "default",
) -> IRModule:
    """Attach a verified ``transfer_plan`` (orchestration + staging slots) to ``module``."""
    execution, contracts = plan_heterogeneous_execution(
        module, capture_mode=capture_mode, default_domain=default_domain,
    )
    payload = {
        "schema": TRANSFER_PLAN_SCHEMA,
        "execution": execution.to_data(),
        "staging_slots": [item.to_data() for item in contracts],
    }
    updated = replace(module, metadata={**dict(module.metadata), TRANSFER_PLAN_KEY: payload})
    return verify_module(updated)


__all__ = [
    "StagingSlotContract",
    "TRANSFER_PLAN_KEY",
    "TRANSFER_PLAN_SCHEMA",
    "plan_heterogeneous_execution",
    "plan_transfers",
]
