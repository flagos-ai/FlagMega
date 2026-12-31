# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Stateless grouped causal dynamic convolution."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from flagmega.errors import IRSchemaError
from flagmega.ir.core.model import DistributedType, IRType, Node
from flagmega.ir.ops.core import (
    OpCost,
    OpDefinition,
    attribute_parameter,
    input_parameter,
    op_definition,
    tensor_nbytes,
)
from flagmega.ir.types import DType
from flagmega.ir.types.distributed_inference import all_broadcast, broadcast_type, placement_of, tensor_of
from flagmega.ir.types.type_pattern import is_tensor


@op_definition(
    "nn.dynamic_conv",
    namespace="nn",
    functional_name="dynamic_conv",
    display_name="NN.DynamicConv",
)
class DynamicConv(OpDefinition):
    """Grouped causal convolution with static base taps plus per-token group deltas.

    ``value`` has shape ``[T, H]``; ``dynamic_weights`` has shape
    ``[T, 2 * K * (H // group_size)]`` laid out as ``(side, tap, group)``;
    ``base_kernel`` has shape ``[2, K, H]``.
    """
    distribution_strategy = "broadcast"

    standalone_task_domain = True
    value = input_parameter(is_tensor())
    dynamic_weights = input_parameter(is_tensor())
    base_kernel = input_parameter(is_tensor())
    side = attribute_parameter(default=0)
    group_size = attribute_parameter()
    kernel_size = attribute_parameter(default=2)

    @classmethod
    def normalize_attrs(cls, attributes: Mapping[str, object]) -> dict[str, object]:
        attrs = super().normalize_attrs(attributes)
        side = attrs["side"]
        group_size = attrs["group_size"]
        kernel_size = attrs["kernel_size"]
        if type(side) is not int or side not in (0, 1):
            raise IRSchemaError("nn.dynamic_conv side must be 0 or 1.")
        if type(group_size) is not int or group_size <= 0:
            raise IRSchemaError("nn.dynamic_conv group_size must be a positive integer.")
        if type(kernel_size) is not int or kernel_size <= 0:
            raise IRSchemaError("nn.dynamic_conv kernel_size must be a positive integer.")
        return {"side": side, "group_size": group_size, "kernel_size": kernel_size}

    @classmethod
    def infer_type(cls, inputs: Sequence[Node], attrs: Mapping[str, object]) -> IRType:
        val_type = cls.value.type_of(inputs)
        dyn_type = cls.dynamic_weights.type_of(inputs)
        base_type = cls.base_kernel.type_of(inputs)
        val, dyn, base = (tensor_of(item) for item in (val_type, dyn_type, base_type))
        floats = {DType.BFLOAT16, DType.FLOAT16, DType.FLOAT32}
        if val.dtype not in floats or dyn.dtype not in floats or base.dtype not in floats:
            raise IRSchemaError("nn.dynamic_conv requires floating-point operands.")
        if val.rank != 2 or dyn.rank != 2 or base.rank != 3:
            raise IRSchemaError("nn.dynamic_conv expects value[T,H], dynamic_weights[T,2*K*G], base_kernel[2,K,H].")
        seq_dim, hidden_dim = val.shape
        if not hidden_dim.is_fixed:
            raise IRSchemaError("nn.dynamic_conv requires fixed hidden dimension.")
        hidden = hidden_dim.fixed_value
        group_size = int(attrs["group_size"])
        kernel_size = int(attrs["kernel_size"])
        if hidden % group_size != 0:
            raise IRSchemaError("nn.dynamic_conv hidden dimension must be divisible by group_size.")
        groups = hidden // group_size
        if dyn.shape[0] != seq_dim or not dyn.shape[1].is_fixed or dyn.shape[1].fixed_value != 2 * kernel_size * groups:
            raise IRSchemaError("nn.dynamic_conv dynamic_weights shape is incompatible with value and group_size.")
        if (
            not all(d.is_fixed for d in base.shape)
            or tuple(d.fixed_value for d in base.shape) != (2, kernel_size, hidden)
        ):
            raise IRSchemaError("nn.dynamic_conv base_kernel must have shape (2, kernel_size, hidden).")
        placement = placement_of(val_type, dyn_type, base_type)
        if placement is None:
            return val
        if not all(
            isinstance(item, DistributedType) and all_broadcast(item)
            for item in (val_type, dyn_type, base_type)
        ):
            raise IRSchemaError("Distributed nn.dynamic_conv requires replicated operands.")
        return broadcast_type(val, placement)

    @classmethod
    def cost(cls, node: Node) -> OpCost:
        return OpCost(bytes_written=tensor_nbytes(tensor_of(node.type)), notes=("dynamic_conv",))


__all__ = ["DynamicConv"]
