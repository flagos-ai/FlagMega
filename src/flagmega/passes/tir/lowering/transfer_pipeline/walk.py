# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Traverse launch occurrences and inspect transfer dependencies."""

from __future__ import annotations

from flagmega.errors import IRVerificationError
from flagmega.ir.tir import (
    Block,
    For,
    IfThenElse,
    KernelDispatch,
    KernelInvoke,
    Let,
    PrimFunctionCall,
    Sequential,
    iter_tir_children,
)


def _execution_occurrences(body: Sequential, path=()):
    """Stable pre-rewrite paths: Sequential field indices, -1 for For.body.

    No names, value equality, or object identity define a barrier occurrence.
    Both selection and rewriting use the unchanged input schedule tree.
    """
    result = []
    for index, statement in enumerate(body.fields):
        field_path = (*path, index)
        if isinstance(statement, Sequential):
            result.extend(_execution_occurrences(statement, field_path))
        elif isinstance(statement, For) and statement.domain.step is not None:
            result.extend(_execution_occurrences(statement.body, (*field_path, -1)))
        else:
            result.append((field_path, statement))
    return tuple(result)


def _execution_order(body: Sequential) -> tuple[object, ...]:
    """Flatten Sequential and counted loops; other structures stay atomic."""
    return tuple(statement for _, statement in _execution_occurrences(body))


def _validate_structured_pipeline_placement(
    body: Sequential,
    is_pipeline_operation,
    function_name: str,
    function_kind: str,
) -> None:
    for statement in _structural_expressions(body):
        if isinstance(statement, For) and statement.domain.step is not None:
            # A counted loop executes its body a proven number of times, so a
            # stage inside it keeps push/pop paired once the region mirrors the
            # loop. Conditional and scoped forms below have no such guarantee.
            continue
        if not isinstance(statement, (For, IfThenElse, Let, Block)):
            continue
        if any(
            is_pipeline_operation(child)
            for child in _descendants(statement)
        ):
            raise IRVerificationError(
                f"{function_kind} @{function_name} contains a transfer-pipeline "
                f"stage under {type(statement).__name__}; producer/consumer "
                "lowering requires a straight-line stage order."
            )


def _structural_expressions(statement):
    yield statement
    for child in iter_tir_children(statement):
        yield from _structural_expressions(child)


def _descendants(statement):
    for child in iter_tir_children(statement):
        yield child
        yield from _descendants(child)


def _statement_calls(statement) -> tuple[PrimFunctionCall, ...]:
    if isinstance(statement, (PrimFunctionCall, KernelInvoke)):
        return (statement,)
    return tuple(
        child
        for child in _descendants(statement)
        if isinstance(child, (PrimFunctionCall, KernelInvoke))
    )


def _statement_dispatches(statement) -> tuple[KernelDispatch, ...]:
    if isinstance(statement, KernelDispatch):
        return (statement,)
    return tuple(
        child
        for child in _descendants(statement)
        if isinstance(child, KernelDispatch)
    )


def _statement_shared_buffers(statement) -> tuple:
    operations = (*_statement_calls(statement), *_statement_dispatches(statement))
    result = []
    seen = set()
    for operation in operations:
        for buffer in operation.shared_workspace_buffers:
            identity = (
                buffer.mem_span.buffer.id,
                str(buffer.mem_span.absolute_start),
                str(buffer.mem_span.absolute_end),
            )
            if identity not in seen:
                seen.add(identity)
                result.append(buffer)
    return tuple(result)


def _statement_writes(statement) -> tuple[str, ...]:
    operations = (*_statement_calls(statement), *_statement_dispatches(statement))
    return tuple(dict.fromkeys(
        value for operation in operations for value in operation.writes
    ))


def _statement_call_ids(statement) -> tuple[str, ...]:
    return tuple(call.call_id for call in _statement_calls(statement))


def _writes_transfer_source(sources, writes, spans):
    if sources.intersection(writes):
        return True
    # Views/subspans retain their own logical IDs. The physical span, not
    # name equality, determines whether the producer observes a prior write.
    return any(spans[source].may_alias(spans[written])
               for source in sources if source in spans
               for written in writes if written in spans)
