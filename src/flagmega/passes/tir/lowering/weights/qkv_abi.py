# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Qkv abi."""

from __future__ import annotations

from dataclasses import replace

from flagmega.errors import IRVerificationError
from flagmega.ir import DistributedType, Node, kernel_dispatch_of, logical_type
from flagmega.ir.ops.core import get_definition
from flagmega.ir.tir import PrimParameter
from flagmega.ir.tir.kernels.kernel_definition import replace_kernel_dispatch
from flagmega.passes.tir.lowering.weights.qkv_discovery import _trace_parameter_adapter
from flagmega.passes.tir.lowering.weights.qkv_layout import (
    _K_WEIGHT_INDEX,
    _PACKED_QKV_FUSED_RHS,
    _Q_WEIGHT_INDEX,
    _V_WEIGHT_INDEX,
    _WEIGHT_INDICES,
)


def _rewrite_kernel(function, plan):
    dispatch = kernel_dispatch_of(function)
    assert dispatch is not None
    q_parameter = function.runtime_parameters[_Q_WEIGHT_INDEX]
    fused_parameter = PrimParameter(
        f"{q_parameter.name}_qkv_fused",
        plan.fused_type,
        q_parameter.role,
    )
    parameters = []
    for index, parameter in enumerate(function.runtime_parameters):
        if index == _Q_WEIGHT_INDEX:
            parameters.append(fused_parameter)
        elif index not in {_K_WEIGHT_INDEX, _V_WEIGHT_INDEX}:
            parameters.append(parameter)
    parameters.extend(function.output_parameters)
    parameters.extend(function.workspaces)
    argument_names = []
    for index, name in enumerate(dispatch.arguments):
        if index == _Q_WEIGHT_INDEX:
            argument_names.append(fused_parameter.name)
        elif index not in {_K_WEIGHT_INDEX, _V_WEIGHT_INDEX}:
            argument_names.append(name)
    removed_names = {dispatch.arguments[index] for index in _WEIGHT_INDICES}
    reads = tuple(
        fused_parameter.name
        if value == dispatch.arguments[_Q_WEIGHT_INDEX]
        else value
        for value in dispatch.reads
        if value not in removed_names
        or value == dispatch.arguments[_Q_WEIGHT_INDEX]
    )
    if dispatch.memory_effects:
        fused_effect = next(
            effect
            for name, effect in dispatch.memory_effects
            if name == dispatch.arguments[_Q_WEIGHT_INDEX]
        )
        memory_effects = tuple(
            (fused_parameter.name, fused_effect)
            if name == dispatch.arguments[_Q_WEIGHT_INDEX]
            else (name, effect)
            for name, effect in dispatch.memory_effects
            if name not in removed_names
            or name == dispatch.arguments[_Q_WEIGHT_INDEX]
        )
    else:
        memory_effects = ()
    semantic_parameters = _rewrite_distribution_contract(
        dispatch.semantic_parameters,
        function,
        plan,
        owner="semantic TIR selection",
    )
    microkernel = dispatch.microkernel
    if microkernel is not None:
        microkernel = replace(
            microkernel,
            parameters=_rewrite_distribution_contract(
                microkernel.parameters,
                function,
                plan,
                owner="TIR microkernel selection",
            ),
        )
    rewritten = replace(
        dispatch,
        semantic_op=_PACKED_QKV_FUSED_RHS[dispatch.semantic_op],
        arguments=tuple(argument_names),
        inplace_alias_candidates=(),
        semantic_parameters=semantic_parameters,
        semantic_attrs={
            **dict(dispatch.semantic_attrs),
            "projection_n_capacities": plan.projection_n_capacities,
        },
        microkernel=microkernel,
        reads=reads,
        memory_effects=memory_effects,
    )
    return replace_kernel_dispatch(
        function,
        rewritten,
        parameters=tuple(parameters),
    )


def _rewrite_distribution_contract(parameters, function, plan, *, owner):
    """Keep the selected distributed ABI atomic with the PrimFunction ABI."""

    result = dict(parameters)
    distribution = result.get("distribution")
    if not hasattr(distribution, "get"):
        return result
    input_types = tuple(distribution.get(
        "input_types", function.runtime_parameter_types
    ))
    if len(input_types) != len(function.runtime_parameters):
        raise IRVerificationError(
            f"Packed-QKV {owner} has a stale distributed input ABI.",
        )
    if tuple(input_types[index] for index in _WEIGHT_INDICES) != plan.source_types:
        raise IRVerificationError(
            f"Packed-QKV {owner} distributed RHS types disagree with its "
            "PrimFunction ABI.",
        )
    rewritten_inputs = []
    for index, value_type in enumerate(input_types):
        if index == _Q_WEIGHT_INDEX:
            rewritten_inputs.append(plan.fused_type)
        elif index not in {_K_WEIGHT_INDEX, _V_WEIGHT_INDEX}:
            rewritten_inputs.append(value_type)
    result["distribution"] = {
        **dict(distribution),
        "input_types": tuple(rewritten_inputs),
    }
    return result


def _rewrite_graph_function(function, plan):
    by_q = {group.q_index: group for group in plan.parameter_groups.values()}
    removed = {
        index
        for group in plan.parameter_groups.values()
        for index in (group.k_index, group.v_index)
    }
    parameters = []
    for index, parameter in enumerate(function.parameters):
        if index in removed:
            continue
        group = by_q.get(index)
        parameters.append(group.fused_parameter.id if group is not None else parameter)
    return replace(function, parameters=tuple(parameters))


def _rewrite_call_inputs(node, groups, plan, module, fused_values):
    by_q = {group.q_index: group for group in groups}
    removed = {
        index for group in groups for index in (group.k_index, group.v_index)
    }
    parameter_groups = {
        group.indices: group for group in plan.parameter_groups.values()
    }
    parameter_indices = {
        parameter: index for index, parameter in enumerate(plan.function.parameters)
    }
    helpers: list[Node] = []
    inputs: list[str] = []
    for index, input_id in enumerate(node.inputs):
        if index in removed:
            continue
        group = by_q.get(index)
        if group is None:
            inputs.append(input_id)
            continue
        actual_ids = tuple(node.inputs[value] for value in group.indices)
        actual_root_ids = tuple(
            _trace_parameter_adapter(value, module, parameter_indices)[0]
            for value in actual_ids
        )
        actual_parameter_indices = tuple(
            parameter_indices.get(value, -1) for value in actual_root_ids
        )
        parameter_group = parameter_groups.get(actual_parameter_indices)
        if parameter_group is not None:
            inputs.append(parameter_group.fused_parameter.id)
            continue
        cache_key = (plan.function.name, actual_ids, group.fused_type)
        if cache_key in fused_values:
            inputs.append(fused_values[cache_key])
            continue
        suffix = "qkv_fused" if len(groups) == 1 else f"qkv_fused_{index}"
        actual_nodes = tuple(module.node_map[value] for value in actual_ids)
        concat_inputs = actual_nodes
        concat_axis = 1
        distributed_materialization = tuple(
            isinstance(value, DistributedType)
            for value in group.materialization_types
        )
        if any(distributed_materialization) and not all(distributed_materialization):
            raise IRVerificationError(
                f"Packed-QKV call {node.id!r} has mixed materialization domains.",
                stage=module.stage,
                node_id=node.id,
            )
        if all(distributed_materialization):
            materialize = get_definition("distributed.materialize_local_shards")
            local_values = []
            for ordinal, (source, desired_type) in enumerate(zip(
                actual_nodes, group.materialization_types, strict=True
            )):
                assert isinstance(desired_type, DistributedType)
                materialize_source = source
                if source.type != desired_type:
                    if logical_type(source.type) != logical_type(desired_type):
                        raise IRVerificationError(
                            f"Packed-QKV call {node.id!r} cannot view RHS "
                            f"{ordinal} as its selected distributed type.",
                            stage=module.stage,
                            node_id=node.id,
                        )
                    view = get_definition("distributed.sharded_view")
                    viewed = view.prepare(
                        (source,), {"new_type": desired_type}
                    )
                    materialize_source = Node(
                        f"{node.id}.{suffix}.view_{ordinal}",
                        "distributed.sharded_view",
                        (source.id,),
                        viewed.result_type,
                        viewed.effect,
                        viewed.attrs,
                        {
                            "canonicalized_from": source.id,
                            "packed_layout": "selected_sbp_view",
                        },
                    )
                    helpers.append(materialize_source)
                prepared = materialize.prepare((materialize_source,), {})
                helper = Node(
                    f"{node.id}.{suffix}.source_{ordinal}",
                    "distributed.materialize_local_shards",
                    (materialize_source.id,),
                    prepared.result_type,
                    prepared.effect,
                    prepared.attrs,
                    {
                        "canonicalized_from": source.id,
                        "packed_layout": "owner_major_local_shards",
                    },
                )
                helpers.append(helper)
                local_values.append(helper)
            concat_inputs = tuple(local_values)
            concat_axis = 2
        definition = get_definition("tensors.concat")
        prepared = definition.prepare(concat_inputs, {"axis": concat_axis})
        if prepared.result_type != group.fused_type:
            raise IRVerificationError(
                f"Packed-QKV fused RHS type disagrees at call {node.id!r}.",
                stage=module.stage,
                node_id=node.id,
            )
        helper = Node(
            f"{node.id}.{suffix}",
            "tensors.concat",
            tuple(value.id for value in concat_inputs),
            prepared.result_type,
            prepared.effect,
            prepared.attrs,
            {
                "canonicalized_from": actual_ids,
                "packed_layout": "k_major",
            },
        )
        helpers.append(helper)
        fused_values[cache_key] = helper.id
        inputs.append(helper.id)
    return tuple(inputs), tuple(helpers)
