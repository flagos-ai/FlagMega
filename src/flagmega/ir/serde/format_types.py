# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Compact nncase-style diagnostic printers for FlagMega IR and TIR."""

from __future__ import annotations

from collections.abc import Mapping
from enum import Enum
from math import prod
from typing import Any

from flagmega.ir.core.model import (
    AnyType,
    CallableType,
    DistributedType,
    InvalidType,
    IRType,
    Node,
    NoneType,
    RefType,
    TensorLayout,
    TensorType,
    TupleType,
)
from flagmega.ir.core.region import InlineRegion
from flagmega.ir.ops.core import get_definition
from flagmega.ir.types import DType, MaskVectorType, PointerType, QuantizedTensorType, VectorType
from flagmega.ir.types.dim_expr import Dimension
from flagmega.ir.types.distributed_type import (
    SBP,
    BlockCyclicSplit,
    ContiguousSplit,
    Placement,
    SBPBroadCast,
    SBPExclusive,
    SBPPartial,
    SBPSplit,
    SplitDistribution,
    SplitStage,
)

_DTYPE_DISPLAY_NAMES = {
    DType.BOOL: "bool",
    DType.INT32: "i32",
    DType.INT64: "i64",
    DType.BFLOAT16: "bf16",
    DType.FLOAT16: "f16",
    DType.FLOAT32: "f32",
    DType.FLOAT8_E4M3FN: "F8_E4M3",
    DType.UINT8: "U8",
}


def _type_text(value: IRType) -> str:
    if isinstance(value, QuantizedTensorType):
        dimensions = ",".join(str(item) for item in value.shape)
        domain = "" if value.device_domain is None else f"@{value.device_domain}"
        dtype_text = _data_type_text(value.logical_dtype)
        return f"{dtype_text}[{dimensions}]<{value.encoding.name}, {value.layout.kind}>{domain}"
    if isinstance(value, AnyType):
        return "any"
    if isinstance(value, InvalidType):
        return f"invalid<{value.reason}>"
    if isinstance(value, NoneType):
        return "none"
    if isinstance(value, TensorType):
        return _tensor_type_text(value)
    if isinstance(value, TupleType):
        suffix = "..." if value.is_variadic else ""
        return "(" + ", ".join(_type_text(item) for item in value.fields) + suffix + ")"
    if isinstance(value, CallableType):
        parameters = ", ".join(_type_text(item) for item in value.parameters)
        return f"fn({parameters}) -> {_type_text(value.return_type)}"
    if isinstance(value, RefType):
        fields = ", ".join(f"{name}: {_type_text(field)}" for name, field in value.fields)
        return f"&{value.name}{{{fields}}}"
    if isinstance(value, DistributedType):
        return _distributed_result_type_text(value, wrapper="{")
    return type(value).__name__


def _script_type_text(value: IRType) -> str:
    if isinstance(value, QuantizedTensorType):
        dimensions = ",".join(str(item) for item in value.shape)
        domain = "" if value.device_domain is None else f"@{value.device_domain}"
        dtype_text = _data_type_text(value.logical_dtype)
        return f"{dtype_text}[{dimensions}]<{value.encoding.name}, {value.layout.kind}>{domain}"
    if isinstance(value, DistributedType):
        return _distributed_result_type_text(value, wrapper="Dist(")
    if isinstance(value, TupleType):
        suffix = "..." if value.is_variadic else ""
        return "(" + ", ".join(_script_type_text(item) for item in value.fields) + suffix + ")"
    if isinstance(value, CallableType):
        parameters = ", ".join(_script_type_text(item) for item in value.parameters)
        return f"fn({parameters}) -> {_script_type_text(value.return_type)}"
    if isinstance(value, RefType):
        fields = ", ".join(f"{name}: {_script_type_text(field)}" for name, field in value.fields)
        return f"&{value.name}{{{fields}}}"
    return _type_text(value)


def _tensor_type_text(value: TensorType) -> str:
    dimensions = ",".join(str(item) for item in value.shape)
    domain = "" if value.device_domain is None else f"@{value.device_domain}"
    return f"{_data_type_text(value.dtype)}[{dimensions}]{_layout_suffix(value.layout)}{domain}"


def _data_type_text(value) -> str:
    if isinstance(value, VectorType):
        lanes = ",".join(str(lane) for lane in value.lanes)
        return f"{_DTYPE_DISPLAY_NAMES[value.elem_type]}<{lanes}>"
    if isinstance(value, PointerType):
        return f"*{_data_type_text(value.elem_type)}"
    if isinstance(value, MaskVectorType):
        return f"mask<{value.style.value},{value.element_bits},{value.lanes}>"
    return _DTYPE_DISPLAY_NAMES[value]


def _layout_suffix(value: TensorLayout) -> str:
    if value == TensorLayout():
        return ""
    properties = [f"layout={value.tag}"]
    if value.storage is not None:
        properties.append(f"storage={value.storage.to_data()}")
    if value.order:
        properties.append("order=[" + ",".join(str(axis) for axis in value.order) + "]")
    if value.strides:
        properties.append(
            "strides=["
            + ",".join("?" if stride is None else str(stride) for stride in value.strides)
            + "]"
        )
    if value.vector_lanes:
        properties.append("vector_lanes=[" + ",".join(str(lane) for lane in value.vector_lanes) + "]")
    return "{" + ", ".join(properties) + "}"


def _distributed_definition_text(value: DistributedType, *, script: bool = False) -> str:
    tensor = _tensor_type_text(value.tensor)
    policies = ",".join(_sbp_text(policy) for policy in value.axis_policies)
    partial = "" if value.partial is None else _sbp_text(value.partial)
    if value.exclusive is None:
        body = f"{tensor}, ({policies}), {value.placement}, Partial: {partial}"
    else:
        body = f"{tensor}, ({policies}), {value.placement}, Partial: {partial}, Exclusive: {_sbp_text(value.exclusive)}"
    return f"Dist({body})" if script else body


def _distributed_result_type_text(value: DistributedType, *, wrapper: str) -> str:
    tensor = _tensor_type_text(value.tensor)
    policies = ",".join(_sbp_text(policy) for policy in value.axis_policies)
    local_shape = ",".join(_local_dimension_text(value, axis) for axis in range(value.tensor.rank))
    partial = "" if value.partial is None else _sbp_text(value.partial)
    closing = "}" if wrapper == "{" else ")"
    if value.exclusive is None:
        return f"{wrapper}{tensor}, ({policies}), [{local_shape}], {partial}{closing}"
    return f"{wrapper}{tensor}, ({policies}), [{local_shape}], {partial}, {_sbp_text(value.exclusive)}{closing}"


def _local_dimension_text(value: DistributedType, tensor_axis: int) -> str:
    dimension = value.tensor.shape[tensor_axis]
    policy = value.axis_policies[tensor_axis]
    if not isinstance(policy, SBPSplit):
        return str(dimension)

    divisor = prod(value.placement.hierarchy[axis] for axis in policy.hierarchy_axes)
    if dimension.is_fixed:
        quotient, remainder = divmod(dimension.fixed_value, divisor)
        local = str(quotient) if remainder == 0 else f"⌈{dimension}/{divisor}⌉"
    else:
        local = f"ceil_div({dimension},{divisor})"
    owners = "".join(f"@{value.placement.name[axis]}" for axis in policy.hierarchy_axes)
    return local + owners


def _sbp_text(value: SBP) -> str:
    if isinstance(value, SBPBroadCast):
        return "B"
    if isinstance(value, SBPExclusive):
        owner = "0" if value.owner_coordinates is None else ",".join(str(item) for item in value.owner_coordinates)
        return f"E([{','.join(str(item) for item in value.axes)}]@[{owner}])"
    if isinstance(value, SBPPartial):
        axes = ",".join(str(axis) for axis in value.axes)
        return f"P([{axes}], {value.reduce_op.value.title()})"
    if isinstance(value, SBPSplit):
        return "S(" + ", ".join(_split_stage_text(stage) for stage in value.stages) + ")"
    raise TypeError(f"Unsupported SBP value {type(value).__name__}.")


def _split_stage_text(value: SplitStage) -> str:
    axes = ",".join(str(axis) for axis in value.hierarchy_axes)
    return f"{_split_distribution_text(value.distribution)}@[{axes}]"


def _split_distribution_text(value: SplitDistribution) -> str:
    if isinstance(value, ContiguousSplit):
        return "C" if value.granularity is None else f"C({value.granularity})"
    if isinstance(value, BlockCyclicSplit):
        return f"BC({value.block_size})"
    raise TypeError(f"Unsupported split distribution {type(value).__name__}.")


def _attributes(values: Mapping[str, Any], *, script: bool = False) -> str:
    return ", ".join(
        f"{_title(key)}: {_value_text(value, script=script)}"
        for key, value in sorted(values.items())
    )


def _title(value: str) -> str:
    return "".join(part[:1].upper() + part[1:] for part in value.split("_"))


def _value_text(value: Any, *, script: bool = False) -> str:
    if isinstance(value, InlineRegion):
        body = "; ".join(f"%{node.id} = {node.op}({', '.join(node.inputs)})" for node in value.nodes)
        return f"region @{value.region.name} {{ {body}; yield {', '.join(value.region.outputs)} }}"
    from flagmega.ir.fusion.model import Fusion
    if isinstance(value, Fusion):
        names = {value.parameter.id: "value"}
        for node in value.nodes[1:]:
            arguments = [names[key] for key in node.inputs]
            if node.attrs:
                arguments.append(_attributes(node.attrs, script=script))
            names[node.id] = f"{get_definition(node.op).display_name}({', '.join(arguments)})"
        return f"fusion(value: {_value_text(value.input_type, script=script)}) => {names[value.output]}"
    if isinstance(value, DistributedType):
        return _distributed_definition_text(value, script=script)
    if isinstance(value, IRType):
        return _script_type_text(value) if script else _type_text(value)
    if isinstance(value, (DType, VectorType, PointerType, MaskVectorType)):
        return _data_type_text(value)
    if isinstance(value, Dimension):
        return str(value)
    if isinstance(value, SBP):
        return _sbp_text(value)
    if isinstance(value, SplitStage):
        return _split_stage_text(value)
    if isinstance(value, SplitDistribution):
        return _split_distribution_text(value)
    if isinstance(value, Placement):
        return str(value)
    if isinstance(value, TensorLayout):
        suffix = _layout_suffix(value)
        return "dense" if not suffix else suffix[1:-1]
    if isinstance(value, Mapping):
        return (
            "{"
            + ", ".join(
                f"{key}: {_value_text(item, script=script)}"
                for key, item in sorted(value.items())
            )
            + "}"
        )
    if isinstance(value, (tuple, list)):
        return "[" + ", ".join(_value_text(item, script=script) for item in value) + "]"
    if isinstance(value, Enum):
        return value.value
    return repr(value)


def _effect_text(node: Node) -> str:
    if node.effect.is_pure:
        return ""
    return f" !{node.effect.kind.value}<{node.effect.resource}>"
