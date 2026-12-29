# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Assign collision-free source locals for serialized logical loop induction variables."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping

from flagmega.abi.package.dim_format import emit_dimension, emit_logical
from flagmega.errors import CodegenError
from flagmega.ir import IRModule, verify_buffer_plan
from flagmega.ir.types.dim_expr import Dimension, DimVar
from flagmega.ir.types.logical_expr import DimCompare, LogicalExpr, LogicalNot


def loop_variable_identifier(name: str) -> str:
    """Return a generated-source loop local name disjoint from IR runtime arguments.

    Runtime argument stems strip leading underscores, and generated entrypoint
    locals use ``_fm_loop_*`` / ``_fm_task`` / ``_fm_state_ptr`` / ``_fm_previous``.
    Prefixing with ``_fm_iv_``, collapsing non-alphanumeric runs to single
    underscores (avoiding reserved C++ ``__`` identifiers), and appending a
    deterministic hash whenever sanitization is lossy keeps every distinct loop
    variable injective and disjoint from both runtime arguments and template locals.
    """
    raw = str(name)
    sanitized = re.sub(r"[^a-zA-Z0-9]+", "_", raw).strip("_") or "loop"
    if sanitized != raw:
        digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:8]
        return f"_fm_iv_{sanitized}_{digest}"
    return f"_fm_iv_{sanitized}"


def _logical_loop_induction_variable(
    module: IRModule,
    value_id: str,
    *,
    call_id: str | None = None,
    active_loop_vars: Mapping[str, str] | None = None,
) -> str | None:
    if call_id is not None:
        node = module.node_map.get(call_id)
        if node is not None and node.op == "control.for":
            region = module.function_map.get(str(node.attrs.get("callee", "")))
            if region is not None and region.parameters and region.parameters[0] == value_id:
                return f"{node.id}_iv"
    matches: list[str] = []
    for node in module.nodes:
        if node.op != "control.for":
            continue
        region = module.function_map.get(str(node.attrs.get("callee", "")))
        if region is not None and region.parameters and region.parameters[0] == value_id:
            matches.append(f"{node.id}_iv")
    if not matches:
        return None
    if active_loop_vars:
        for logical in matches:
            if logical in active_loop_vars:
                return logical
    return matches[0]


def _owning_region(module: IRModule, node_id: str) -> str | None:
    from flagmega.ir.core.graph_walk import function_nodes
    from flagmega.ir.core.region import is_region

    for function in module.functions:
        if not is_region(function):
            continue
        if any(value.id == node_id for value in function_nodes(module, function)):
            return function.name
    return None


def _caller_induction_formal(
    module: IRModule,
    caller_binding: Mapping[str, object] | None,
    function_name: str | None,
) -> str | None:
    if not function_name:
        return None
    for node in module.nodes:
        if node.op != "control.for" or str(node.attrs.get("callee", "")) != function_name:
            continue
        region = module.function_map.get(function_name)
        if region is None or not region.parameters:
            continue
        formal = str(region.parameters[0])
        if caller_binding is not None:
            for item in caller_binding.get("values", ()):
                if (
                    isinstance(item, Mapping)
                    and item.get("role") == "parameter"
                    and item.get("value") == formal
                    and item.get("runtime_argument")
                ):
                    return str(item["runtime_argument"])
        return formal
    return None


def _source_dimension_symbols(
    module: IRModule,
    expression,
    caller_binding: Mapping[str, object] | None,
    node_id: str,
    *,
    active_loop_vars: Mapping[str, str] | None = None,
) -> dict[str, str]:
    symbols: list[str] = []

    def visit(value) -> None:
        if isinstance(value, DimVar):
            if value.symbol not in symbols:
                symbols.append(value.symbol)
            return
        for operand in (
            *getattr(value, "operands", ()),
            *((value.lhs, value.rhs) if isinstance(value, DimCompare) else ()),
            *((value.operand,) if isinstance(value, LogicalNot) else ()),
        ):
            visit(operand)

    visit(expression)
    function_name = (
        str(caller_binding["function"])
        if caller_binding is not None and caller_binding.get("function")
        else _owning_region(module, node_id)
    )
    all_loop_symbols = {f"{node.id}_iv" for node in module.nodes if node.op == "control.for"}
    owned_loop_symbols = (
        {
            f"{node.id}_iv"
            for node in module.nodes
            if node.op == "control.for" and str(node.attrs.get("callee", "")) == function_name
        }
        if function_name
        else set()
    )
    other_loop_symbols = all_loop_symbols - owned_loop_symbols
    local_formal = _caller_induction_formal(module, caller_binding, function_name)
    active = active_loop_vars or {}

    resolved: dict[str, str] = {}
    for symbol in symbols:
        if symbol in active:
            resolved[symbol] = str(active[symbol])
        elif local_formal is not None and symbol not in other_loop_symbols:
            resolved[symbol] = local_formal
        elif symbol in all_loop_symbols:
            resolved[symbol] = loop_variable_identifier(symbol)
        else:
            resolved[symbol] = symbol
    return resolved


def resolve_source_immediate(
    module: IRModule | None,
    caller_binding: Mapping[str, object] | None,
    buffer_id: str,
    fallback: str,
    *,
    call_id: str | None = None,
    active_loop_vars: Mapping[str, str] | None = None,
) -> str:
    """Resolve a serialized scalar immediate to its generated-source expression."""
    if module is None:
        return fallback
    plan = verify_buffer_plan(module)
    seen: set[str] = set()
    current = str(buffer_id)
    while current not in seen:
        seen.add(current)
        buffer = plan.buffer_map.get(current)
        if buffer is None:
            return fallback
        source_id = str(buffer.source_node or current)
        node = module.node_map.get(source_id)
        if node is not None and node.op in {"builtin.scalar_const", "tir.scalar_const"}:
            return repr(node.attrs["value"])
        logical = _logical_loop_induction_variable(
            module, source_id, call_id=call_id, active_loop_vars=active_loop_vars,
        )
        if logical is not None:
            if active_loop_vars and logical in active_loop_vars:
                return str(active_loop_vars[logical])
            return loop_variable_identifier(logical)
        if node is not None and node.op == "shapes.dim_as_tensor":
            expression = node.attrs["expression"]
            symbols = _source_dimension_symbols(
                module,
                expression,
                caller_binding,
                node.id,
                active_loop_vars=active_loop_vars,
            )
            if isinstance(expression, LogicalExpr):
                return emit_logical(expression, symbols=symbols)
            return emit_dimension(expression, symbols=symbols)
        if buffer.alias_of is None:
            break
        current = buffer.alias_of
    return fallback


def resolve_source_view_abi(
    module: IRModule | None,
    caller_binding: Mapping[str, object] | None,
    abi: Mapping[str, object],
    *,
    call_id: str | None = None,
    active_loop_vars: Mapping[str, str] | None = None,
) -> Mapping[str, object]:
    """Return a view ABI copy whose immediate offset bindings use source loop locals."""
    if module is None or caller_binding is None or "view_byte_offset" not in abi:
        return abi
    offset_bindings = abi.get("offset_bindings")
    if not isinstance(offset_bindings, Mapping) or not offset_bindings:
        return abi
    plan = verify_buffer_plan(module)
    scalar_by_physical: dict[str, str] = {}
    for argument in caller_binding.get("arguments", ()):
        if (
            isinstance(argument, Mapping)
            and argument.get("runtime_value_kind") == "scalar"
            and argument.get("buffer") in plan.buffer_map
        ):
            scalar_by_physical[plan.buffer_map[str(argument["buffer"])].physical_id] = str(argument["name"])

    has_immediate = False
    for buffer_id in offset_bindings.values():
        buffer = plan.buffer_map.get(str(buffer_id))
        if buffer is None:
            return abi
        if buffer.physical_id not in scalar_by_physical:
            has_immediate = True
    if not has_immediate:
        return abi

    expressions: dict[str, str] = {}
    for symbol, raw_buffer_id in offset_bindings.items():
        buffer_id = str(raw_buffer_id)
        buffer = plan.buffer_map[buffer_id]
        if buffer.storage != "scalar":
            raise CodegenError("A view offset must reference scalar SSA storage.")
        scalar_arg = scalar_by_physical.get(buffer.physical_id)
        if scalar_arg is not None:
            expressions[str(symbol)] = f"({scalar_arg}).to(tl.int64)"
        else:
            immediate = resolve_source_immediate(
                module,
                caller_binding,
                buffer_id,
                "",
                call_id=call_id,
                active_loop_vars=active_loop_vars,
            )
            if not immediate:
                raise CodegenError(f"View offset {symbol!r} has no source scalar binding.")
            expressions[str(symbol)] = f"tl.full((), {immediate}, tl.int64)"
    return {
        **abi,
        "view_byte_offset_expression": emit_dimension(
            Dimension.from_data(abi["view_byte_offset"]),
            symbols=expressions,
        ),
    }


__all__ = [
    "loop_variable_identifier",
    "resolve_source_immediate",
    "resolve_source_view_abi",
]
