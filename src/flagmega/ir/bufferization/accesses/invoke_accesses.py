# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Derive physical buffer access ranges and immutability proofs for ExecutionFunction invocations."""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass

from flagmega.errors import IRSchemaError, IRVerificationError
from flagmega.ir.bufferization.accesses.range_overlap import (
    AffineSpan,
    byte_spans_may_overlap,
    descriptor_byte_span,
)
from flagmega.ir.bufferization.call_accesses import physical_allocation_identity, physical_identity
from flagmega.ir.bufferization.leaves import buffer_leaf_names
from flagmega.ir.bufferization.mem_span import MemSpan
from flagmega.ir.bufferization.physical_buffer import PhysicalBuffer
from flagmega.ir.bufferization.plan import BufferPlan
from flagmega.ir.core.memory_effect import MemoryAccessMode, expand_memory_effect
from flagmega.ir.core.model import RefType
from flagmega.ir.tir.kernels.kernel_dispatch import kernel_dispatch_of
from flagmega.ir.tir.kernels.kernel_invoke import KernelInvoke
from flagmega.ir.tir.kernels.prim_call_binding import PrimCallBinding
from flagmega.ir.tir.kernels.prim_function_call import PrimFunctionCall
from flagmega.ir.tir.memory.synchronization_range import SynchronizationRange
from flagmega.ir.tir.nodes.buffer import Buffer
from flagmega.ir.tir.nodes.sequential import Sequential


@dataclass(frozen=True)
class PhysicalSpanAccess:
    """One resolved physical byte span accessed by an execution invocation or call frame."""

    storage: str
    physical_id: str
    affine: AffineSpan | None
    offset: int | None
    nbytes: int | None
    is_write: bool


def _reject(module, message: str) -> None:
    raise IRVerificationError(f"Execution buffer access {message}", stage=module.stage)


def _sequential_statements(module, body) -> tuple[object, ...]:
    if not isinstance(body, Sequential):
        _reject(module, "requires static sequential execution bodies.")
    result = []
    for item in body.fields:
        if isinstance(item, Sequential):
            result.extend(_sequential_statements(module, item))
        else:
            result.append(item)
    return tuple(result)


def require_buffer_plan(module) -> BufferPlan:
    """Return the verified BufferPlan attached to ``module.metadata``."""
    raw = module.metadata.get("buffer_plan")
    if raw is None:
        _reject(module, "requires an allocated BufferPlan.")
    return raw if isinstance(raw, BufferPlan) else BufferPlan.from_data(raw)


def _physical_span_parts(module, buffers: BufferPlan, function: str, name: str):
    descriptor = buffers.buffer_map.get(name)
    if descriptor is None:
        _reject(module, f"source access {name!r} has no BufferPlan descriptor.")
    span = descriptor.physical_access_span
    affine, start, size = descriptor_byte_span(descriptor)
    if start is None or size is None or not span.absolute_start.is_fixed or not span.size.is_fixed:
        _reject(module, "requires static physical buffer spans.")
    if affine is not None and (affine[0] == "" or affine[2] != 0 or affine[4] != 0):
        _reject(module, "requires static physical buffer spans.")
    space = buffers.memory_space_map[span.buffer.memory_space]
    identity = physical_identity(buffers, function, descriptor)
    return descriptor, span, space, identity, start, size


def _ranges_for_accesses(
    module,
    buffers: BufferPlan,
    function: str,
    reads: set[str],
    writes: set[str],
    *,
    skip_empty: bool = False,
):
    result = []
    for name in sorted(reads | writes):
        descriptor, span, space, identity, start, size = _physical_span_parts(module, buffers, function, name)
        if size <= 0:
            if skip_empty:
                continue
            _reject(module, f"argument access {name!r} requires a positive byte size.")
        mode = "read_write" if name in reads and name in writes else "write" if name in writes else "read"
        value = Buffer(name, descriptor.dtype, span, descriptor.shape, descriptor.strides)
        result.append((value, SynchronizationRange(space.name, identity, start, size, mode)))
    return tuple(result)


def _pool_span_access(buffers: BufferPlan, function: str, pool) -> PhysicalSpanAccess:
    identity = physical_allocation_identity(buffers, function, pool.memory_space, pool.allocation)
    allocation = buffers.physical_buffer_map.get(pool.allocation) if pool.allocation is not None else None
    if allocation is not None and allocation.affine is not None:
        affine = (
            allocation.affine.symbol,
            allocation.affine.start_base,
            allocation.affine.start_stride,
            allocation.affine.size_base,
            allocation.affine.size_stride,
        )
        if affine[2] == 0 and affine[4] == 0:
            return PhysicalSpanAccess(pool.memory_space, identity, affine, affine[1], affine[3], True)
        return PhysicalSpanAccess(pool.memory_space, identity, affine, None, None, True)
    return PhysicalSpanAccess(pool.memory_space, identity, None, pool.offset, pool.nbytes, True)


def _pool_ranges(module, buffers: BufferPlan, function: str, call) -> tuple[tuple[Buffer, SynchronizationRange], ...]:
    result = []
    for pool in getattr(call, "memory_pools", ()):
        span_access = _pool_span_access(buffers, function, pool)
        if span_access.affine is not None and (
            span_access.offset is None
            or span_access.nbytes is None
            or span_access.affine[2] != 0
            or span_access.affine[4] != 0
        ):
            _reject(module, "requires static physical buffer spans.")
        if span_access.offset is None or span_access.nbytes is None:
            _reject(module, "requires static physical buffer spans.")
        if span_access.nbytes <= 0:
            continue
        allocation = buffers.physical_buffer_map.get(pool.allocation) if pool.allocation is not None else None
        if allocation is not None:
            backing = allocation
            view_start = span_access.offset - allocation.offset if span_access.offset >= allocation.offset else 0
        else:
            space = buffers.memory_space_map.get(pool.memory_space)
            alignment = 1 if space is None else space.alignment
            backing = PhysicalBuffer(
                span_access.physical_id, pool.memory_space, span_access.nbytes, alignment, start=span_access.offset,
            )
            view_start = 0
        name = pool.allocation or f"{pool.memory_space}.pool@{function}"
        value = Buffer(name, "uint8", MemSpan(backing, view_start, span_access.nbytes), (span_access.nbytes,), (1,))
        result.append(
            (
                value,
                SynchronizationRange(
                    span_access.storage,
                    span_access.physical_id,
                    span_access.offset,
                    span_access.nbytes,
                    "read_write",
                ),
            )
        )
    return tuple(result)


def call_physical_spans(
    module,
    buffers: BufferPlan,
    function: str,
    call,
    *,
    include_pools: bool = True,
    require_bounded: bool = False,
) -> tuple[PhysicalSpanAccess, ...]:
    """Collect canonical physical byte spans for explicit effects, workspaces, and caller-owned frames."""
    result: list[PhysicalSpanAccess] = []
    scratch = {binding.actual for binding in getattr(call, "workspaces", ())}
    for name in set((*getattr(call, "reads", ()), *getattr(call, "writes", ()))) | scratch:
        descriptor = buffers.buffer_map.get(name)
        if descriptor is None:
            if require_bounded:
                _reject(module, f"source access {name!r} has no BufferPlan descriptor.")
            continue
        space = buffers.memory_space_map[descriptor.physical_access_span.buffer.memory_space]
        identity = physical_identity(buffers, function, descriptor)
        affine, offset, nbytes = descriptor_byte_span(descriptor)
        if require_bounded and affine is None and (offset is None or nbytes is None):
            _reject(module, f"source access {name!r} requires a bounded physical span.")
        is_write = name in getattr(call, "writes", ()) or name in scratch
        result.append(PhysicalSpanAccess(space.name, identity, affine, offset, nbytes, is_write))
    if include_pools:
        for pool in getattr(call, "memory_pools", ()):
            result.append(_pool_span_access(buffers, function, pool))
    return tuple(result)


def _expanded_dispatch_leaves(module, call, *, allow_synthetic: bool = False):
    """Expand KernelDispatch memory effects (typed or legacy reads/writes) in canonical ABI leaf order."""
    if not isinstance(call, KernelInvoke):
        return None
    callable_map = getattr(module, "kernel_callable_map", None)
    if callable_map is None:
        if allow_synthetic:
            return None
        _reject(module, f"call {call.call_id!r} cannot validate kernel {call.kernel!r} without callable definitions.")
    definition = callable_map.get(call.kernel)
    if definition is None:
        if allow_synthetic:
            return None
        _reject(module, f"call {call.call_id!r} references unknown kernel {call.kernel!r}.")
    dispatch = kernel_dispatch_of(definition)
    if dispatch is None:
        return None
    effects_map = dispatch.memory_effect_map

    def expand_parameters(parameters):
        valid_formals: set[str] = set()
        leaves = {}
        for parameter in parameters:
            if getattr(parameter, "role", None) is not None and parameter.role.value == "metadata":
                continue
            formal_names = (
                tuple(formal.name for formal in parameter.buffers)
                if parameter.buffers
                else buffer_leaf_names(parameter.name, parameter.type)
            )
            valid_formals.update(formal_names)
            effect = effects_map.get(parameter.name)
            if effect is None:
                continue
            try:
                expanded = expand_memory_effect(parameter.type, effect)
            except IRSchemaError as error:
                _reject(module, f"cannot expand memory effect for {call.kernel!r}.{parameter.name}: {error}")
            if len(expanded) != len(formal_names):
                _reject(
                    module,
                    f"memory effect arity disagrees with ABI leaves on {call.kernel!r}.{parameter.name}.",
                )
            for formal_name, leaf_effect in zip(formal_names, expanded, strict=True):
                leaves[formal_name] = (parameter, effect, leaf_effect)
        return valid_formals, leaves

    valid_inputs, input_leaves = expand_parameters(definition.runtime_parameters)
    valid_outputs, output_leaves = expand_parameters(definition.output_parameters)
    return valid_inputs, input_leaves, valid_outputs, output_leaves


def _validate_invoke_against_dispatch(
    module,
    call: KernelInvoke,
    scratch: set[str],
    *,
    allow_synthetic: bool = False,
):
    """Merge declared dispatch leaf effects per actual and reject invoke reads/writes discrepancies."""
    expanded = _expanded_dispatch_leaves(module, call, allow_synthetic=allow_synthetic)
    if expanded is None:
        return None
    valid_inputs, input_leaves, valid_outputs, output_leaves = expanded
    declared_reads: set[str] = set()
    declared_writes: set[str] = set()
    for role_name, bindings, valid_formals, leaf_map in (
        ("argument", call.arguments, valid_inputs, input_leaves),
        ("result", call.results, valid_outputs, output_leaves),
    ):
        for binding in bindings:
            if binding.formal not in valid_formals:
                _reject(
                    module,
                    f"call {call.call_id!r} binds unknown {role_name} ABI leaf {binding.formal!r} "
                    f"on kernel {call.kernel!r}.",
                )
            entry = leaf_map.get(binding.formal)
            if entry is None:
                continue
            _, _, leaf_effect = entry
            mode = leaf_effect.physical_mode
            if mode & MemoryAccessMode.READ:
                declared_reads.add(binding.actual)
            if mode & MemoryAccessMode.WRITE:
                declared_writes.add(binding.actual)
    actual_reads = set(call.reads) | scratch
    actual_writes = set(call.writes) | scratch
    expected_reads = declared_reads | scratch
    expected_writes = declared_writes | scratch
    if expected_reads != actual_reads or expected_writes != actual_writes:
        _reject(
            module,
            f"call {call.call_id!r} disagrees with declared dispatch memory effects "
            f"(missing reads={sorted(expected_reads - actual_reads)}, "
            f"extra reads={sorted(actual_reads - expected_reads)}, "
            f"missing writes={sorted(expected_writes - actual_writes)}, "
            f"extra writes={sorted(actual_writes - expected_writes)}).",
        )
    return input_leaves, output_leaves


def validate_invoke_memory_effects(module, call, *, allow_synthetic: bool = False) -> None:
    """Verify one KernelInvoke's reads/writes exactly match its KernelDispatch memory effects."""
    scratch = {binding.actual for binding in getattr(call, "workspaces", ())}
    _validate_invoke_against_dispatch(module, call, scratch, allow_synthetic=allow_synthetic)


def invoke_physical_accesses(
    module,
    buffers: BufferPlan,
    function: str,
    call,
    *,
    include_pools: bool = True,
    allow_synthetic: bool = False,
):
    """Map one KernelInvoke or PrimFunctionCall's reads, writes, workspaces, and optional pools to ranges."""
    scratch = {binding.actual for binding in getattr(call, "workspaces", ())}
    _validate_invoke_against_dispatch(module, call, scratch, allow_synthetic=allow_synthetic)
    reads, writes = set(call.reads) | scratch, set(call.writes) | scratch
    result = _ranges_for_accesses(module, buffers, function, reads, writes, skip_empty=True)
    if include_pools:
        result += _pool_ranges(module, buffers, function, call)
    return result


_SpanEntry = tuple[AffineSpan | None, int | None, int | None]


def _written_physical_spans(module, buffers: BufferPlan) -> dict[tuple[str, str], list[_SpanEntry]]:
    """Collect conservative written physical spans (effects, workspaces, and pools) across all functions."""
    spans: dict[tuple[str, str], list[_SpanEntry]] = {}
    for source in module.execution_functions:
        for stmt in _sequential_statements(module, source.body):
            if not isinstance(stmt, (KernelInvoke, PrimFunctionCall)):
                continue
            for access in call_physical_spans(
                module, buffers, source.name, stmt, include_pools=True, require_bounded=False,
            ):
                if not access.is_write:
                    continue
                if access.nbytes is None or access.nbytes > 0 or access.affine is not None:
                    spans.setdefault((access.storage, access.physical_id), []).append(
                        (access.affine, access.offset, access.nbytes)
                    )
    return spans


def immutable_buffer_resolver(
    module,
    buffers: BufferPlan,
    *,
    readonly_resources: Collection[str] = frozenset(),
    source_entry: str | None = None,
):
    """Return a predicate proving whether ``(function, buffer_name)`` is immutable across call sites."""
    resources = frozenset(readonly_resources)
    entry = source_entry or (module.heterogeneous_plans[0].source_entry if module.heterogeneous_plans else module.entry)
    written_spans = _written_physical_spans(module, buffers)
    callers: dict[tuple[str, str], list[tuple[str, str]]] = {}
    for source in module.execution_functions:
        for stmt in _sequential_statements(module, source.body):
            if isinstance(stmt, PrimFunctionCall):
                for binding in stmt.arguments:
                    callers.setdefault((stmt.callee, binding.formal), []).append((source.name, binding.actual))

    def has_aliased_write(function: str, name: str) -> bool:
        descriptor = buffers.buffer_map[name]
        space = buffers.memory_space_map[descriptor.physical_access_span.buffer.memory_space]
        identity = physical_identity(buffers, function, descriptor)
        writes = written_spans.get((space.name, identity), ())
        if not writes:
            return False
        lhs_affine, lhs_offset, lhs_nbytes = descriptor_byte_span(descriptor)
        return any(
            byte_spans_may_overlap(lhs_affine, rhs_affine, lhs_offset, lhs_nbytes, rhs_offset, rhs_nbytes)
            for rhs_affine, rhs_offset, rhs_nbytes in writes
        )

    def immutable(function: str, name: str, seen: frozenset[tuple[str, str]] = frozenset()) -> bool:
        key = (function, name)
        if key in seen:
            _reject(module, "recursive immutable binding provenance.")
        if has_aliased_write(function, name):
            return False
        descriptor = buffers.buffer_map[name]
        space = buffers.memory_space_map[descriptor.mem_span.buffer.memory_space]
        if space.kind == "host_readonly" or descriptor.role == "immediate":
            return True
        if function == entry and descriptor.source_node in resources:
            return True
        actuals = callers.get(key, ())
        return bool(actuals) and all(immutable(caller_fn, actual, seen | {key}) for caller_fn, actual in actuals)

    return immutable


def _physical_identity_key(module, buffers: BufferPlan, function: str, name: str):
    _, _, space, identity, start, size = _physical_span_parts(module, buffers, function, name)
    return (space.name, identity, start, size), space.kind


def _is_untouched_ref_input(
    buffers: BufferPlan,
    binding: PrimCallBinding,
    input_leaves: dict,
) -> bool:
    """Return True when ``binding`` passes an untouched leaf of a field-scoped Ref input."""
    entry = input_leaves.get(binding.formal)
    if entry is None:
        return False
    parameter, param_effect, leaf_effect = entry
    if not isinstance(parameter.type, RefType) or not param_effect.field_effects:
        return False
    if leaf_effect.physical_mode != MemoryAccessMode.NONE:
        return False
    descriptor = buffers.buffer_map[binding.actual]
    space = buffers.memory_space_map[descriptor.mem_span.buffer.memory_space]
    return space.kind in {"host", "external"}


def _is_aliased_ref_result(
    module,
    buffers: BufferPlan,
    function: str,
    binding: PrimCallBinding,
    output_leaves: dict,
    ref_input_spans: set[tuple[str, str, int, int]],
) -> bool:
    """Return True when a NONE-effect Ref result leaf aliases an established Ref input leaf."""
    entry = output_leaves.get(binding.formal)
    if entry is None:
        return False
    parameter, _, leaf_effect = entry
    if not isinstance(parameter.type, RefType) or leaf_effect.physical_mode != MemoryAccessMode.NONE:
        return False
    span_key, space_kind = _physical_identity_key(module, buffers, function, binding.actual)
    return space_kind in {"host", "external"} and span_key in ref_input_spans


def invoke_argument_accesses(
    module,
    buffers: BufferPlan,
    function: str,
    call: KernelInvoke,
    *,
    readonly_resources: Collection[str] = frozenset(),
    source_entry: str | None = None,
):
    """Return static physical accesses for all bound arguments, results, and workspaces."""
    scratch = {binding.actual for binding in call.workspaces}
    expanded = _validate_invoke_against_dispatch(module, call, scratch)
    reads, writes = set(call.reads) | scratch, set(call.writes) | scratch
    result = _ranges_for_accesses(module, buffers, function, reads, writes)
    present = {value.name for value, _ in result}
    missing_inputs = tuple(binding for binding in call.arguments if binding.actual not in present)
    missing_results = tuple(binding for binding in call.results if binding.actual not in present)
    if missing_inputs or missing_results:
        immutable = immutable_buffer_resolver(
            module, buffers, readonly_resources=readonly_resources, source_entry=source_entry,
        )
        input_leaves, output_leaves = expanded if expanded is not None else ({}, {})
        ref_input_spans: set[tuple[str, str, int, int]] = set()
        for binding in call.arguments:
            entry = input_leaves.get(binding.formal)
            if entry is None:
                continue
            parameter, _, _ = entry
            if isinstance(parameter.type, RefType):
                span_key, space_kind = _physical_identity_key(module, buffers, function, binding.actual)
                if space_kind in {"host", "external"}:
                    ref_input_spans.add(span_key)
        for binding in missing_inputs:
            if _is_untouched_ref_input(buffers, binding, input_leaves):
                continue
            if buffers.buffer_map[binding.actual].storage == "scalar" and immutable(function, binding.actual):
                continue
            _reject(module, "an argument without memory effects must be a proven immutable scalar.")
        for binding in missing_results:
            if _is_aliased_ref_result(module, buffers, function, binding, output_leaves, ref_input_spans):
                continue
            if buffers.buffer_map[binding.actual].storage == "scalar" and immutable(function, binding.actual):
                continue
            _reject(module, "an argument without memory effects must be a proven immutable scalar.")
        names = set(dict.fromkeys(binding.actual for binding in (*missing_inputs, *missing_results)))
        result += _ranges_for_accesses(module, buffers, function, names, set())
    return result


__all__ = [
    "PhysicalSpanAccess",
    "call_physical_spans",
    "immutable_buffer_resolver",
    "invoke_argument_accesses",
    "invoke_physical_accesses",
    "require_buffer_plan",
    "validate_invoke_memory_effects",
]
