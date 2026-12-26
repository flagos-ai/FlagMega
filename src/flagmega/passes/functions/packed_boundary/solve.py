# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Solve."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import replace
from typing import TYPE_CHECKING

from flagmega.errors import IRVerificationError
from flagmega.ir import IRModule, Node
from flagmega.ir.core.graph_walk import function_nodes
from flagmega.ir.ops.core import get_definition
from flagmega.passes.core.worker_count import default_search_workers
from flagmega.passes.functions.packed_boundary.rewrite import _sanitize_name

if TYPE_CHECKING:
    from flagmega.passes.functions.packed_boundary.types import _FunctionLayout, _InputLayout


_IDENTITY_VARIANT_PENALTY = 1000


_LOCAL_TRANSFORM_COST_SCALE = 10


def _select_layouts(
    module: IRModule,
    candidates: dict[str, tuple[_FunctionLayout, ...]],
    users: dict[str, tuple[Node, ...]],
    calls: dict[str, tuple[Node, ...]],
) -> dict[str, _FunctionLayout]:
    if not candidates:
        return {}
    try:
        from ortools.sat.python import cp_model
    except ImportError as error:  # pragma: no cover - exercised in packaging.
        raise RuntimeError(
            "FunctionBoundaryLayoutPropagation requires OR-Tools CP-SAT; "
            "install ortools==9.10.4067."
        ) from error

    model = cp_model.CpModel()
    variables = {}
    for function_name, variants in candidates.items():
        choices = []
        for index, _ in enumerate(variants):
            variable = model.NewBoolVar(
                f"function_layout__{_sanitize_name(function_name)}__{index}")
            variables[(function_name, index)] = variable
            choices.append(variable)
        model.AddExactlyOne(choices)

    overrides = module.metadata.get("function_boundary_layout_choices", {})
    if not isinstance(overrides, Mapping):
        raise IRVerificationError(
            "metadata.function_boundary_layout_choices must be a mapping from "
            "function name to candidate id.",
            stage=module.stage,
        )
    for function_name, candidate_id in overrides.items():
        variants = candidates.get(str(function_name))
        if variants is None:
            raise IRVerificationError(
                f"Function-boundary layout override references function "
                f"{function_name!r} with no candidates.",
                stage=module.stage,
            )
        matching = [
            index
            for index, variant in enumerate(variants)
            if variant.candidate_id == str(candidate_id)
        ]
        if not matching:
            valid = tuple(variant.candidate_id for variant in variants)
            raise IRVerificationError(
                f"Unknown function-boundary layout candidate {candidate_id!r} "
                f"for @{function_name}; expected one of {valid!r}.",
                stage=module.stage,
            )
        model.Add(variables[(str(function_name), matching[0])] == 1)

    model.Minimize(sum(
        _estimate_variant_cost(
            module,
            variant,
            users,
            calls[function_name],
        ) * variables[(function_name, index)]
        for function_name, variants in candidates.items()
        for index, variant in enumerate(variants)
    ))
    validation = model.Validate()
    if validation:
        raise IRVerificationError(
            f"Function-boundary layout CP-SAT model is invalid: {validation}",
            stage=module.stage,
        )
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = _positive_env_float(
        "FLAGMEGA_LAYOUT_SOLVE_MAX_TIME", 10.0)
    solver.parameters.num_search_workers = _positive_env_int(
        "FLAGMEGA_LAYOUT_SOLVE_WORKERS", default_search_workers())
    status = solver.Solve(model)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        raise IRVerificationError(
            "Function-boundary layout CP-SAT solve failed: "
            f"{solver.StatusName(status)}.",
            stage=module.stage,
        )
    selected = {}
    for function_name, variants in candidates.items():
        variant = next(
            variant
            for index, variant in enumerate(variants)
            if solver.BooleanValue(variables[(function_name, index)])
        )
        if not variant.is_identity:
            selected[function_name] = variant
    return selected


def _estimate_variant_cost(
    module: IRModule,
    layout: _FunctionLayout,
    users: dict[str, tuple[Node, ...]],
    calls: tuple[Node, ...],
) -> int:
    owned = {node.id for node in function_nodes(module, layout.function)}
    transform_count = sum(
        node.op in {
            "tensors.pack",
            "tensors.unpack",
            "tensors.permute",
            "tensors.bitcast",
        }
        for node in module.nodes
        if node.id in owned
    )
    call_count = max(len(calls), 1)
    if layout.is_identity:
        return (
            _IDENTITY_VARIANT_PENALTY
            + transform_count * _LOCAL_TRANSFORM_COST_SCALE
        ) * call_count

    removed = sum(len(item.pack_ids) for item in layout.inputs.values())
    removed += sum(
        item.unpack_id is not None for item in layout.outputs.values())
    added = sum(
        bool(
            tuple(
                user
                for user in users.get(item.parameter_id, ())
                if user.id in owned and user.id not in item.pack_ids
            )
            or item.parameter_id in layout.function.outputs
            or any(
                output.packed_id == item.parameter_id
                or (output.source_pack and output.source_id == item.parameter_id)
                for output in layout.outputs.values()
            )
        )
        for item in layout.inputs.values()
    )
    added += sum(item.source_pack for item in layout.outputs.values())
    local_cost = (
        transform_count - removed + added
    ) * _LOCAL_TRANSFORM_COST_SCALE
    adapter_cost = len(layout.inputs) + sum(
        item.restore_at_caller for item in layout.outputs.values())
    satisfied_demands = 0
    for call in calls:
        values = {0: call.id}
        if len(layout.function.outputs) != 1:
            values = {
                int(user.attrs["index"]): user.id
                for user in users.get(call.id, ())
                if user.op == "builtin.get_item"
            }
        for index, item in layout.outputs.items():
            value_id = values.get(index)
            if value_id is None:
                continue
            satisfied_demands += sum(
                user.op == item.source_op
                and user.attrs == item.pack_attrs
                and user.type == item.packed_type
                for user in users.get(value_id, ())
            )
    return (
        (local_cost + adapter_cost) * call_count
        - satisfied_demands * _LOCAL_TRANSFORM_COST_SCALE
    )


def _filter_inapplicable_inputs(
    module: IRModule,
    layout: _FunctionLayout,
    calls: tuple[Node, ...],
) -> _FunctionLayout:
    """Reject an input contract when one caller cannot apply its transform."""

    applicable: dict[int, _InputLayout] = {}
    for index, item in layout.inputs.items():
        for call in calls:
            argument = module.node_map[call.inputs[index]]
            if argument.type == item.packed_type:
                continue
            if (
                argument.op == item.restore_op
                and argument.attrs == item.restore_attrs
                and module.node_map[argument.inputs[0]].type == item.packed_type
            ):
                continue
            try:
                inferred = get_definition(item.transform_op).infer_type(
                    (argument,), item.pack_attrs)
            except (KeyError, TypeError, ValueError):
                break
            if inferred != item.packed_type:
                break
        else:
            applicable[index] = item
    return replace(layout, inputs=applicable)


def _positive_env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        value = float(raw)
    except ValueError as error:
        raise ValueError(f"{name} must be a positive number, got {raw!r}.") from error
    if value <= 0:
        raise ValueError(f"{name} must be positive, got {raw!r}.")
    return value


def _positive_env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        value = int(raw)
    except ValueError as error:
        raise ValueError(f"{name} must be a positive integer, got {raw!r}.") from error
    if value <= 0:
        raise ValueError(f"{name} must be positive, got {raw!r}.")
    return value
