# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Structural and MemSpan verification for buffer-plan v6."""

from __future__ import annotations

from collections.abc import Mapping
from weakref import ReferenceType, ref

from flagmega.errors import IRVerificationError
from flagmega.ir.bufferization.plan import BUFFER_PLAN_SCHEMA, BufferPlan
from flagmega.ir.bufferization.verification.bindings import _verify_bindings
from flagmega.ir.bufferization.verification.functions import _verify_function_abis
from flagmega.ir.bufferization.verification.storage import (
    _verify_buffer_descriptors,
    _verify_expert_bank,
    _verify_physical_allocations,
)
from flagmega.ir.bufferization.verification.workspaces import (
    _verify_prim_function_abis,
    _verify_prim_function_shared_workspaces,
)
from flagmega.ir.core.model import IRModule

_VERIFIED_BUFFER_PLANS: dict[int, tuple[ReferenceType[IRModule], BufferPlan]] = {}
_PARSED_BUFFER_PLANS: dict[int, tuple[ReferenceType[Mapping], BufferPlan]] = {}


def _parse_buffer_plan(data: Mapping) -> BufferPlan:
    """Parse one canonical immutable metadata object once.

    Validation below intentionally remains module-specific: execution
    functions and graph ABIs can change while retaining the same serialized
    allocation plan during late TIR passes.
    """

    identity = id(data)
    cached = _PARSED_BUFFER_PLANS.get(identity)
    if cached is not None and cached[0]() is data:
        return cached[1]
    plan = BufferPlan.from_data(data)

    def discard(reference: ReferenceType[Mapping], *, key: int = identity) -> None:
        current = _PARSED_BUFFER_PLANS.get(key)
        if current is not None and current[0] is reference:
            _PARSED_BUFFER_PLANS.pop(key, None)

    try:
        reference = ref(data, discard)
    except TypeError:
        return plan
    _PARSED_BUFFER_PLANS[identity] = (reference, plan)
    return plan


def verify_buffer_plan(module: IRModule) -> BufferPlan:
    identity = id(module)
    cached = _VERIFIED_BUFFER_PLANS.get(identity)
    if cached is not None and cached[0]() is module:
        return cached[1]
    data = module.metadata.get("buffer_plan")
    if not isinstance(data, Mapping):
        raise IRVerificationError(
            f"bufferized TIR requires {BUFFER_PLAN_SCHEMA} metadata.",
            stage=module.stage,
        )
    if data.get("schema") != BUFFER_PLAN_SCHEMA:
        raise IRVerificationError(
            f"bufferized TIR requires {BUFFER_PLAN_SCHEMA} metadata.",
            stage=module.stage,
        )
    plan = _parse_buffer_plan(data)
    buffers = plan.buffer_map
    physical_buffers = plan.physical_buffer_map
    functions = plan.function_map
    spaces = _verify_plan_metadata(module, plan, buffers, physical_buffers, functions)

    _verify_physical_allocations(module, plan, spaces, functions)

    _verify_buffer_descriptors(module, plan, spaces, buffers, functions, physical_buffers)

    _verify_nonoverlap(plan)
    _verify_function_abis(module, plan)
    _verify_prim_function_abis(module, plan)
    _verify_prim_function_shared_workspaces(module, plan)
    _verify_entry_storage(module, plan, buffers, functions)

    _verify_expert_bank(module, plan)
    def discard(reference: ReferenceType[IRModule], *, key: int = identity) -> None:
        current = _VERIFIED_BUFFER_PLANS.get(key)
        if current is not None and current[0] is reference:
            _VERIFIED_BUFFER_PLANS.pop(key, None)

    _VERIFIED_BUFFER_PLANS[identity] = (ref(module, discard), plan)
    return plan


def _verify_entry_storage(module, plan, buffers, functions):
    _verify_bindings(plan.entry_inputs, buffers, "entry input")
    _verify_bindings(plan.entry_outputs, buffers, "entry output")
    entry_pool = functions[module.entry].memory_pool_map.get(plan.default_workspace)
    if entry_pool is None:
        raise IRVerificationError(
            f"Entry function has no default {plan.default_workspace!r} memory pool."
        )
    if plan.workspace_bytes != entry_pool.scope_bytes:
        raise IRVerificationError("Module workspace size must equal the entry function workspace.")
    if plan.alignment != entry_pool.alignment:
        raise IRVerificationError("Module workspace alignment must equal the entry function ABI.")
    rdata_end = max((
        value.offset + value.nbytes for value in plan.physical_buffers
        if value.memory_space == "rdata"
    ), default=0)
    if rdata_end > plan.rdata_bytes:
        raise IRVerificationError("Readonly allocations exceed the declared rdata image.")


def _verify_plan_metadata(module, plan, buffers, physical_buffers, functions):
    spaces = {value.name: value for value in plan.memory_spaces}
    if len(spaces) != len(plan.memory_spaces):
        raise IRVerificationError(
            "Buffer plan memory-space identities must be unique.",
            stage=module.stage,
        )
    workspace_space = plan.workspace_memory_space
    if (
        not workspace_space.supports_lifetime_reuse
        or workspace_space.allocation_scope.value != "function"
        or workspace_space.kind == "shared"
    ):
        raise IRVerificationError(
            f"Default workspace {workspace_space.name!r} must be a non-shared "
            "function-scoped lifetime-managed memory space."
        )
    if len(buffers) != len(plan.buffers):
        raise IRVerificationError("Buffer plan logical ids must be unique.", stage=module.stage)
    if len(physical_buffers) != len(plan.physical_buffers):
        raise IRVerificationError("Buffer plan physical ids must be unique.", stage=module.stage)
    if len(functions) != len(plan.functions) or set(functions) != set(module.function_map):
        raise IRVerificationError(
            "Buffer plan must contain exactly one ABI for every IR function.", stage=module.stage
        )
    call_ids = [call.call for function in plan.functions for call in function.calls]
    if len(call_ids) != len(set(call_ids)):
        raise IRVerificationError("Call buffer ABI ids must be unique.", stage=module.stage)
    kernel_call_ids = [
        call.call for function in plan.functions for call in function.kernel_calls
    ]
    if len(kernel_call_ids) != len(set(kernel_call_ids)):
        raise IRVerificationError("Kernel-call workspace ABI ids must be unique.", stage=module.stage)
    expected_allocator = {"optimized": "ortools-cp-sat/no-overlap-2d", "fast": "first-fit/lifetime"}
    if plan.optimization_level not in expected_allocator:
        raise IRVerificationError(f"Unsupported buffer optimization level {plan.optimization_level!r}.")
    if plan.allocator != expected_allocator[plan.optimization_level]:
        raise IRVerificationError(f"Unsupported buffer allocator {plan.allocator!r}.")
    if any(record.allocator != plan.allocator for record in plan.allocation_records):
        raise IRVerificationError("Buffer allocation records do not match the selected allocator.")
    return spaces


def _verify_nonoverlap(plan: BufferPlan) -> None:
    values = [
        value for value in plan.physical_buffers
        if plan.memory_space_map[value.memory_space].supports_lifetime_reuse
    ]
    for index, lhs in enumerate(values):
        for rhs in values[index + 1:]:
            if lhs.function != rhs.function:
                continue
            if lhs.memory_space != rhs.memory_space:
                continue
            time_overlap = (
                int(lhs.live_start) <= int(rhs.live_end)
                and int(rhs.live_start) <= int(lhs.live_end)
            )
            if not time_overlap or not lhs.nbytes or not rhs.nbytes:
                continue
            if lhs.affine is not None or rhs.affine is not None:
                if lhs.affine is None or rhs.affine is None or lhs.affine.symbol != rhs.affine.symbol:
                    raise IRVerificationError(
                        f"Physical allocations {lhs.id!r} and {rhs.id!r} have inconsistent affine symbols in "
                        f"@{lhs.function}."
                    )
                la, ra = lhs.affine, rhs.affine
                lhs_before_rhs = (
                    la.start_base + la.size_base <= ra.start_base
                    and la.start_stride + la.size_stride <= ra.start_stride
                )
                rhs_before_lhs = (
                    ra.start_base + ra.size_base <= la.start_base
                    and ra.start_stride + ra.size_stride <= la.start_stride
                )
                if not (lhs_before_rhs or rhs_before_lhs):
                    raise IRVerificationError(
                        f"Affine physical allocations {lhs.id!r} and {rhs.id!r} may overlap while live in "
                        f"@{lhs.function}."
                    )
                continue
            byte_overlap = (
                lhs.offset < rhs.offset + rhs.nbytes
                and rhs.offset < lhs.offset + lhs.nbytes
            )
            if byte_overlap:
                raise IRVerificationError(
                    f"Physical allocations {lhs.id!r} and {rhs.id!r} overlap while live in "
                    f"@{lhs.function}."
                )


__all__ = ["verify_buffer_plan"]
