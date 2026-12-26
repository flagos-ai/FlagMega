# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Qkv discovery."""

from __future__ import annotations

from flagmega.errors import IRVerificationError
from flagmega.ir import IRModule, Node, kernel_dispatch_of, logical_type
from flagmega.ir.core.graph_walk import callee_first_functions, function_nodes
from flagmega.passes.tir.lowering.weights.qkv_layout import (
    _K_WEIGHT_INDEX,
    _PACKED_QKV,
    _Q_WEIGHT_INDEX,
    _V_WEIGHT_INDEX,
    _WEIGHT_INDICES,
    _CallGroup,
    _FunctionPlan,
    _fused_weight_type,
    _KernelPlan,
    _ParameterGroup,
    _projection_n_capacity,
)


def _discover_kernel_plans(module: IRModule) -> dict[str, _KernelPlan]:
    plans: dict[str, _KernelPlan] = {}
    for function in module.kernel_callable_map.values():
        dispatch = kernel_dispatch_of(function)
        if dispatch is None or dispatch.semantic_op not in _PACKED_QKV:
            continue
        input_arity = len(_PACKED_QKV[dispatch.semantic_op].input_parameters)
        if (
            len(function.runtime_parameters) != input_arity
            or len(dispatch.arguments) != input_arity
        ):
            raise IRVerificationError(
                f"Packed-QKV PrimFunction @{function.name} requires "
                f"{input_arity} input operands.",
                stage=module.stage,
            )
        if str(dispatch.semantic_attrs.get("rhs_layout", "")) != "k_major":
            raise IRVerificationError(
                "Packed-QKV TIR canonicalization requires K-major RHS values.",
                stage=module.stage,
            )
        source_types = tuple(
            function.runtime_parameters[index].type for index in _WEIGHT_INDICES
        )
        fused_type = _fused_weight_type(source_types, function.name)
        if len(function.output_parameters) != 3:
            raise IRVerificationError(
                f"Packed-QKV PrimFunction @{function.name} requires three outputs.",
                stage=module.stage,
            )
        capacities = tuple(
            _projection_n_capacity(parameter.type, function.name)
            for parameter in function.output_parameters
        )
        plans[function.name] = _KernelPlan(
            function,
            fused_type,
            source_types,
            capacities,
        )
    return plans


def _discover_function_plans(module, kernel_plans):
    plans: dict[str, _FunctionPlan] = {}
    call_owners: dict[str, str] = {}
    for function in callee_first_functions(module):
        plan = _FunctionPlan(function, {}, {}, set(), set(), set())
        parameter_indices = {
            parameter: index for index, parameter in enumerate(function.parameters)
        }
        for node in function_nodes(module, function):
            if node.op != "tir.call":
                continue
            callee_name = str(node.attrs.get("callee", ""))
            groups: list[_CallGroup] = []
            kernel_plan = kernel_plans.get(callee_name)
            if kernel_plan is not None:
                groups.append(_CallGroup(
                    _Q_WEIGHT_INDEX,
                    _K_WEIGHT_INDEX,
                    _V_WEIGHT_INDEX,
                    kernel_plan.source_types,
                    kernel_plan.source_types,
                    kernel_plan.fused_type,
                ))
            elif callee_name in plans:
                callee_plan = plans[callee_name]
                groups.extend(
                    _CallGroup(
                        group.q_index,
                        group.k_index,
                        group.v_index,
                        group.source_types,
                        group.materialization_types,
                        group.fused_type,
                    )
                    for group in callee_plan.parameter_groups.values()
                )
            if not groups:
                continue
            plan.call_groups[node.id] = tuple(groups)
            call_owners[node.id] = function.name
            for group in groups:
                _discover_parameter_group(
                    module,
                    plan,
                    node,
                    group,
                    parameter_indices,
                )
        plans[function.name] = plan
    return plans, call_owners


def _discover_parameter_group(module, plan, call, call_group, parameter_indices):
    try:
        actual_ids = tuple(call.inputs[index] for index in call_group.indices)
    except IndexError as error:
        raise IRVerificationError(
            f"Packed-QKV contract call {call.id!r} has an incomplete ABI.",
            stage=module.stage,
            node_id=call.id,
        ) from error
    actual_types = tuple(module.node_map[value].type for value in actual_ids)
    if actual_types != call_group.source_types:
        raise IRVerificationError(
            f"Packed-QKV contract call {call.id!r} has incompatible weight types.",
            stage=module.stage,
            node_id=call.id,
        )
    traced = tuple(
        _trace_parameter_adapter(value, module, parameter_indices)
        for value in actual_ids
    )
    root_ids = tuple(value[0] for value in traced)
    root_types = tuple(module.node_map[value].type for value in root_ids)
    adapter_chains = tuple(value[1] for value in traced)
    parameter_membership = tuple(value in parameter_indices for value in root_ids)
    if not any(parameter_membership):
        return
    if not all(parameter_membership):
        raise IRVerificationError(
            f"Packed-QKV call {call.id!r} mixes parameter and local weight values.",
            stage=module.stage,
            node_id=call.id,
        )
    triple = tuple(parameter_indices[value] for value in root_ids)
    if len(set(triple)) != 3:
        raise IRVerificationError(
            f"Packed-QKV parameter group in @{plan.function.name} contains duplicates.",
            stage=module.stage,
            node_id=call.id,
        )
    existing = plan.parameter_groups.get(triple)
    if existing is None:
        claimed = {
            index
            for group in plan.parameter_groups.values()
            for index in group.indices
        }
        if claimed.intersection(triple):
            raise IRVerificationError(
                f"Packed-QKV parameter groups overlap in @{plan.function.name}.",
                stage=module.stage,
                node_id=call.id,
            )
        q_parameter = module.node_map[root_ids[0]]
        fused_id = f"{q_parameter.id}.qkv_fused"
        fused_parameter = Node(
            fused_id,
            "builtin.var",
            (),
            call_group.fused_type,
            attrs={"name": f"{q_parameter.attrs['name']}_qkv_fused"},
            metadata={
                **dict(q_parameter.metadata),
                "canonicalized_from": root_ids,
                "packed_layout": "k_major",
            },
        )
        plan.parameter_groups[triple] = _ParameterGroup(
            *triple,
            root_types,
            call_group.materialization_types,
            call_group.fused_type,
            fused_parameter,
        )
    elif (
        existing.source_types != root_types
        or existing.materialization_types != call_group.materialization_types
        or existing.fused_type != call_group.fused_type
    ):
        raise IRVerificationError(
            f"Packed-QKV parameter group {triple} in @{plan.function.name} "
            "has incompatible layouts.",
            stage=module.stage,
            node_id=call.id,
        )
    for input_index, adapters in zip(call_group.indices, adapter_chains, strict=True):
        if not adapters:
            plan.allowed_parameter_uses.add((call.id, input_index))
            continue
        plan.parameter_adapters.update(adapters)
        plan.allowed_parameter_uses.add((adapters[-1], 0))
        plan.allowed_adapter_uses.add((call.id, input_index))
        plan.allowed_adapter_uses.update(
            (outer, 0) for outer in adapters[:-1]
        )


def _trace_parameter_adapter(actual_id, module, parameter_indices):
    current = actual_id
    adapters: list[str] = []
    while current not in parameter_indices:
        node = module.node_map[current]
        if not _is_parameter_adapter(node, module):
            break
        adapters.append(node.id)
        current = node.inputs[0]
    return current, tuple(adapters)


def _is_parameter_adapter(node, module) -> bool:
    """Recognize ABI-only views/boxing that fused-RHS materialization absorbs.

    AutoDistribution is allowed to lower a function-parameter reshard to a
    selected ``tir.call`` before this pre-bufferize ABI pass.  Such a call is
    still an adapter, not an independent packed-weight producer: the fused
    owner-major readonly-data recipe at the outermost caller performs the same
    source-to-selected-layout mapping for all three weights at once.  Only the
    typed, unary ``distributed.boxing`` contract is admitted here; arbitrary
    TIR calls must remain visible and therefore prevent parameter fusion.
    """

    if len(node.inputs) != 1:
        return False
    if node.op == "distributed.sharded_view":
        return True
    if node.op != "tir.call":
        return False
    callee = module.kernel_callable_map.get(str(node.attrs.get("callee", "")))
    if callee is None:
        return False
    dispatch = kernel_dispatch_of(callee)
    if (
        dispatch is None
        or dispatch.semantic_op != "distributed.boxing"
        or len(callee.runtime_parameters) != 1
    ):
        return False
    source = module.node_map[node.inputs[0]]
    return (
        source.type == callee.runtime_parameter_types[0]
        and node.type == callee.runtime_return_type
        and logical_type(source.type) == logical_type(node.type)
    )


def _verify_no_independent_parameter_uses(module, plans):
    for plan in plans.values():
        parameter_ids = {
            plan.function.parameters[index]
            for group in plan.parameter_groups.values()
            for index in group.indices
        }
        for output in plan.function.outputs:
            if output in parameter_ids:
                raise IRVerificationError(
                    f"Packed-QKV weight parameter {output!r} in @{plan.function.name} "
                    "has an independent reference as a function result.",
                    stage=module.stage,
                    node_id=output,
                )
        for node in function_nodes(module, plan.function):
            for index, input_id in enumerate(node.inputs):
                if (
                    input_id in parameter_ids
                    and (node.id, index) not in plan.allowed_parameter_uses
                ):
                    raise IRVerificationError(
                        f"Packed-QKV weight parameter {input_id!r} in "
                        f"@{plan.function.name} has an independent reference.",
                        stage=module.stage,
                        node_id=node.id,
                    )
                if (
                    input_id in plan.parameter_adapters
                    and (node.id, index) not in plan.allowed_adapter_uses
                ):
                    raise IRVerificationError(
                        f"Packed-QKV parameter adapter {input_id!r} in "
                        f"@{plan.function.name} has an independent reference.",
                        stage=module.stage,
                        node_id=node.id,
                    )
