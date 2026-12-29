# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Reference evaluation for builtin operators."""

from __future__ import annotations

from flagmega.compiler.core.evaluator.providers.registry import register_evaluator
from flagmega.ir.ops.builtin.parameter_bank import ParameterBankValue
from flagmega.ir.ops.core import get_definition
from flagmega.ir.types import VectorType
from flagmega.ir.types.distributed_inference import tensor_of


@register_evaluator('builtin.const_asset')
def evaluate_const_asset(cls, node, arguments, context):
    return context.constant_asset_value(node)


@register_evaluator('builtin.get_item')
def evaluate_get_item(cls, node, arguments, context):
    return cls.value.read(arguments)[int(cls.index.read(arguments, node.attrs))]


@register_evaluator('builtin.none')
def evaluate_none_value(cls, node, arguments, context):
    return None


@register_evaluator('builtin.parameter_bank')
def evaluate_parameter_bank(cls, node, arguments, context):
    return ParameterBankValue(node, context)


@register_evaluator('control.bank_get')
def evaluate_bank_get(cls, node, arguments, context):
    return arguments[0].row(arguments[1])


@register_evaluator('builtin.scalar_const')
def evaluate_scalar_const(cls, node, arguments, context):
    return context.torch.tensor(
        node.attrs["value"], dtype=context.torch_dtype(node.type.dtype),
        device=getattr(context, "device", None),
    )


@register_evaluator('builtin.splat_const')
def evaluate_splat_const(cls, node, arguments, context):
    del arguments
    value_type = tensor_of(node.type)
    dtype = value_type.dtype.elem_type if isinstance(value_type.dtype, VectorType) else value_type.dtype
    shape = tuple(dimension.fixed_value for dimension in value_type.shape)
    if isinstance(value_type.dtype, VectorType):
        shape = (*shape, *value_type.dtype.lanes)
    return context.torch.full(
        shape,
        node.attrs["value"],
        dtype=context.torch_dtype(dtype),
        device=getattr(context, "device", None),
    )


@register_evaluator('builtin.tuple')
def evaluate_tuple_value(cls, node, arguments, context):
    return tuple(arguments)


@register_evaluator('builtin.var')
def evaluate_var(cls, node, arguments, context):
    value = context.input_value(node)
    context.validate_value(node, value)
    return value


@register_evaluator('builtin.weight')
def evaluate_weight(cls, node, arguments, context):
    value = context.weight_value(node)
    context.validate_value(node, value)
    return value


@register_evaluator('builtin.fused_region')
def evaluate_fused_region(cls, node, arguments, context):
    body = node.attrs["region"]
    from flagmega.compiler.core.evaluator.core.context import EvaluationContext

    context = EvaluationContext(
        body.module, torch=context.torch, inputs=context.inputs, weights=context.weights,
        constant_assets=context.constant_assets, retain_values=False,
    )
    nodes = body.module.node_map
    local = dict(zip(body.region.parameters, arguments, strict=True))
    for parameter, value in local.items():
        context.validate_value(nodes[parameter], value)

    def value_at(identity):
        if identity not in local:
            child = nodes[identity]
            operands = tuple(value_at(key) for key in child.inputs)
            with context.call_scope(child, operands, value_at):
                value = get_definition(child.op).evaluate(child, operands, context)
            context.validate_value(child, value)
            local[identity] = value
        return local[identity]

    try:
        outputs = tuple(value_at(identity) for identity in body.region.outputs)
        return outputs[0] if len(outputs) == 1 else outputs
    finally:
        value_at = None
