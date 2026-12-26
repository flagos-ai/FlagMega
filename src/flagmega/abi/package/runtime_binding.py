# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Runtime binding."""

from __future__ import annotations

from copy import deepcopy

from flagmega.abi.package.call_abi import describe_function_call_abi
from flagmega.errors import CodegenError
from flagmega.ir import IRModule, verify_buffer_plan
from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe
from flagmega.ir.types.dim_expr import Dimension, DimVar, dim, dim_variable_bounds, iter_dim_vars

# Legacy runtime-binding operand orders remain part of the artifact wire format.
_WHOLE_HEAD_VARIANTS = frozenset({
    "whole_head_sm90_core_v4", "whole_head_sm90_norm_v4", "whole_head_sm90_prep_v4",
    "whole_head_sm90_core_v5", "whole_head_sm90_norm_v5", "whole_head_sm90_prep_v5", "whole_head_sm90_state_load_v5",
})

FUNCTION_RUNTIME_BINDING_SCHEMA = "flagmega.function-runtime-binding/v1"
DEVICE_CONTEXT_ABI = "runtime-handles/v2"
DEVICE_CONTEXT_HANDLES = ("device_mem_ptr", "device_comm_ptr")
DEVICE_CONTEXT_MODE = "device_context_mode"
DEVICE_CONTEXT_ARGUMENTS = (*DEVICE_CONTEXT_HANDLES, DEVICE_CONTEXT_MODE)


def runtime_dimension_arguments(binding) -> dict[str, str]:
    """Map ABI symbols to their physical scalar parameters in canonical order."""
    return {symbol: f"dim_{symbol}" for symbol in binding.get("runtime_dim_symbols", ())}


def describe_function_runtime_binding(
    module: IRModule,
    *,
    function_name: str | None = None,
    call_abi: dict[str, object] | None = None,
) -> dict[str, object]:
    """Attach every call buffer to an external or pooled pointer root.

    The result is independent of model roles.  External function values become
    explicit pointer arguments, readonly data uses its module pool, and
    SAT-allocated temporaries use target-declared function-relative pools.
    Views and aliases resolve by physical-buffer identity, not SSA spelling.
    """

    from flagmega.abi.package.runtime_storage_bindings import (
        _bind_call_buffers,
        _bind_runtime_pools,
        _is_runtime_pool_storage,
    )

    plan = verify_buffer_plan(module)
    name = module.entry if function_name is None else str(function_name)
    call_abi = deepcopy(
        describe_function_call_abi(module, function_name=name)
        if call_abi is None
        else call_abi
    )
    try:
        function_plan = plan.function_map[name]
    except KeyError as error:
        raise CodegenError(
            f"Cannot bind runtime arguments for unknown function {name!r}."
        ) from error

    argument_by_physical: dict[str, str] = {}
    arguments: list[dict[str, object]] = []
    value_bindings: list[dict[str, object]] = []
    # Final names come from one package-wide allocation, because the C++
    # backend keys argument types by name across every function.
    argument_names, pool_names = _package_argument_names(plan)
    final_names = argument_names[name]

    def add_external(
        value: str,
        buffer_ids: tuple[str, ...],
        role: str,
    ) -> None:
        for index, buffer_id in enumerate(buffer_ids):
            buffer = plan.buffer_map[buffer_id]
            if _is_runtime_pool_storage(plan, buffer.storage):
                value_bindings.append({
                    "role": role,
                    "value": value,
                    "buffer": buffer_id,
                    "storage": buffer.storage,
                    "runtime_argument": None,
                })
                continue
            existing = argument_by_physical.get(buffer.physical_id)
            if existing is not None:
                value_bindings.append({
                    "role": role,
                    "value": value,
                    "buffer": buffer_id,
                    "storage": buffer.storage,
                    "runtime_argument": existing,
                    "alias": True,
                })
                continue
            argument = final_names[(role, value, index)]
            argument_by_physical[buffer.physical_id] = argument
            arguments.append({
                "name":
                argument,
                "role":
                role,
                "value":
                value,
                "buffer":
                buffer_id,
                **({"runtime_value_kind": "scalar",
                    "scalar_dtype": buffer.dtype.value} if buffer.storage == "scalar" else {}),
            })
            value_bindings.append({
                "role": role,
                "value": value,
                "buffer": buffer_id,
                "storage": buffer.storage,
                "runtime_argument": argument,
                "alias": False,
            })

    for value, buffer_ids in function_plan.parameters:
        add_external(value, buffer_ids, "parameter")
    for value, buffer_ids in function_plan.outputs:
        add_external(value, buffer_ids, "result")

    used_storages = _used_storages(plan, call_abi, value_bindings)
    pools = _bind_runtime_pools(module, plan, name, used_storages, pool_names)
    pool_by_storage = {
        str(value["storage"]): str(value["name"]) for value in pools
    }
    for value in value_bindings:
        if value["runtime_argument"] is None:
            value["runtime_argument"] = pool_by_storage[str(value["storage"])]
            value["alias"] = True

    _bind_call_buffers(module, plan, name, call_abi, pool_by_storage, argument_by_physical)
    dynamic_shapes = _runtime_shape_binding(plan, function_plan, value_bindings, call_abi)

    return {
        "schema": FUNCTION_RUNTIME_BINDING_SCHEMA,
        "function": name,
        "arguments": arguments,
        "values": value_bindings,
        "pools": pools,
        "signature": [
            value["name"]
            for value in (*arguments, *pools)
        ],
        "call_abi": call_abi,
        **dynamic_shapes,
    }


def _buffer_logical_shape(buffer):
    if buffer.logical_shape is not None:
        return buffer.logical_shape
    if buffer.distributed_type is not None:
        return buffer.distributed_type.tensor.shape
    return tuple(dim(capacity) for capacity in buffer.shape)


def _runtime_shape_binding(plan, function_plan, value_bindings, call_abi):
    from flagmega.abi.package.runtime_storage_bindings import _is_runtime_pool_storage

    buffer_ids = {buffer for _, buffers in function_plan.values for buffer in buffers}
    buffer_ids.update(value["buffer"] for value in value_bindings)
    dimensions = [axis for buffer_id in buffer_ids for axis in _buffer_logical_shape(plan.buffer_map[buffer_id])]
    for pool in function_plan.memory_pools:
        if pool.affine is not None:
            dimensions.append(DimVar(pool.affine.symbol, pool.affine.lower_bound, pool.affine.upper_bound))
    for launch in call_abi.get("program_launches", ()):
        recipe = TaskLaunchRecipe.from_data(launch["launch_recipe"])
        dimensions.extend(axis for axis in (recipe.work_size, getattr(recipe, "token_rows", None))
                          if isinstance(axis, Dimension))
    bounds = dim_variable_bounds(variable for axis in dimensions for variable in iter_dim_vars(axis))
    if not bounds:
        return {}

    external = []
    for value in value_bindings:
        buffer = plan.buffer_map[value["buffer"]]
        if _is_runtime_pool_storage(plan, buffer.storage) or buffer.storage == "scalar":
            continue
        shape = _buffer_logical_shape(buffer)
        external.append({
            "name": value["runtime_argument"],
            "role": value["role"],
            "value": value["value"],
            "buffer": buffer.id,
            "rank": len(shape),
            "capacity_shape": list(buffer.shape),
            "strides": list(buffer.strides),
            "logical_shape": [axis.to_data() for axis in shape],
            "axes": [
                {"axis": index, "expression": axis.to_data(),
                 "symbols": sorted({variable.symbol for variable in iter_dim_vars(axis)})}
                for index, axis in enumerate(shape)
            ],
        })
    return {
        "runtime_dim_symbols": sorted(bounds),
        "dim_bounds": {symbol: list(bounds[symbol]) for symbol in sorted(bounds)},
        "external_dim_bindings": external,
    }


def _used_storages(plan, call_abi, value_bindings):
    from flagmega.abi.package.runtime_storage_bindings import _is_runtime_pool_storage

    used_storages = {
        str(value["storage"])
        for value in value_bindings
        if _is_runtime_pool_storage(plan, str(value["storage"]))
    }
    for call in call_abi["kernel_calls"]:
        for parameter in (
            *call["inputs"],
            *call["outputs"],
            *call["workspaces"],
        ):
            for binding in parameter["buffers"]:
                used_storages.add(str(binding["abi"]["storage"]))
    for binding in call_abi.get('loop_buffers', {}).values():
        used_storages.add(str(binding['abi']['storage']))

    for event in call_abi["events"]:
        if event["kind"] != "function_call":
            continue
        for edge in (*event["arguments"], *event["results"]):
            used_storages.add(str(edge["actual_abi"]["storage"]))
        used_storages.update(
            str(frame["memory_space"])
            for frame in event["memory_pools"]
        )
        # A callee may read module-scope storage this function never names in
        # an argument edge, such as readonly data reached through a parameter
        # bank. The pool must still be forwarded, so take the transitive
        # closure of what the callees actually touch.
        used_storages.update(_callee_pool_storages(plan, str(event["callee"])))

    return used_storages


def _loop_induction_variable(module: IRModule, value_id: str) -> str | None:
    """Return the loop variable name when a value is a body's induction formal."""
    for node in module.nodes:
        if node.op != "control.for":
            continue
        region = module.function_map.get(str(node.attrs.get("callee", "")))
        if region is not None and region.parameters and region.parameters[0] == value_id:
            return f"{node.id}_iv"
    return None


def _callee_pool_storages(plan, name: str, seen: frozenset[str] = frozenset()) -> set[str]:
    """Return every runtime pool storage a callee and its callees touch."""
    from flagmega.abi.package.runtime_storage_bindings import _is_runtime_pool_storage

    if name in seen:
        return set()
    function_plan = plan.function_map.get(name)
    if function_plan is None:
        return set()
    seen = seen | {name}
    result: set[str] = set()
    for _value, ids in (
        *function_plan.parameters,
        *function_plan.outputs,
        *function_plan.values,
    ):
        for buffer_id in ids:
            buffer = plan.buffer_map.get(buffer_id)
            if buffer is not None and _is_runtime_pool_storage(plan, buffer.storage):
                result.add(str(buffer.storage))
    for call in function_plan.calls:
        result.update(_callee_pool_storages(plan, call.callee, seen))
    return result


def _dimension_symbols(module, expression, function_name=None) -> dict[str, str]:
    """Bind a dimension expression's symbols to generated source names.

    The symbol names a loop's induction value. Inside the loop body that value
    arrives as the body's own induction formal, so bind the symbol to that
    parameter rather than to the caller's loop variable, which is not in
    scope there.
    """
    from flagmega.ir.types.dim_expr import DimVar
    from flagmega.ir.types.logical_expr import DimCompare, LogicalNot

    names: dict[str, str] = {}

    def visit(value) -> None:
        if isinstance(value, DimVar):
            names[value.symbol] = value.symbol
            return
        for operand in (
            *getattr(value, "operands", ()),
            *((value.lhs, value.rhs) if isinstance(value, DimCompare) else ()),
            *((value.operand,) if isinstance(value, LogicalNot) else ()),
        ):
            visit(operand)

    visit(expression)
    local = _local_induction_formal(module, function_name)
    if local is not None:
        return {symbol: local for symbol in names}
    return names


def _owning_region(module, node_id):
    """Return the loop-body function whose closure contains this node."""
    from flagmega.ir.core.graph_walk import function_nodes
    from flagmega.ir.core.region import is_region

    for function in module.functions:
        if not is_region(function):
            continue
        if any(value.id == node_id for value in function_nodes(module, function)):
            return function.name
    return None


def _local_induction_formal(module, function_name):
    """Return this function's induction formal when it is a loop body."""
    if function_name is None:
        return None
    for node in module.nodes:
        if node.op != "control.for" or str(node.attrs.get("callee", "")) != function_name:
            continue
        region = module.function_map.get(function_name)
        if region is not None and region.parameters:
            return region.parameters[0]
    return None


from flagmega.abi.package.runtime_storage_bindings import (
    _package_argument_names as _package_argument_names,
)
from flagmega.abi.package.runtime_storage_bindings import (
    _reserved_argument_name as _reserved_argument_name,
)

__all__ = [
    "FUNCTION_RUNTIME_BINDING_SCHEMA",
    "describe_function_runtime_binding",
]
