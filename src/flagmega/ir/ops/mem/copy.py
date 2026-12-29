# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Explicit cross-device_domain tensor copy operator."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from flagmega.errors import IRSchemaError
from flagmega.ir.core.memory_effect import MemoryEffect
from flagmega.ir.core.model import (
    PURE,
    DistributedType,
    Effect,
    IRType,
    Node,
    TensorType,
    with_device_domain,
)
from flagmega.ir.ops.core import (
    OpCost,
    OpDefinition,
    attribute_parameter,
    input_parameter,
    op_definition,
    tensor_nbytes,
)
from flagmega.ir.types import QuantizedTensorType
from flagmega.ir.types.type_pattern import is_ir_type


def _require_nonempty_str(value: object, label: str) -> str:
    if not isinstance(value, str) or not value or value.strip() != value:
        raise IRSchemaError(f"{label} must be a non-empty stripped string, got {value!r}.")
    return value


@op_definition(
    "mem.copy",
    namespace="mem",
    functional_name="copy",
    display_name="Mem.Copy",
)
class MemCopy(OpDefinition):
    supports_broadcast_lifting = False
    cross_device_domain = True
    execution_queue_kind = "copy"

    value = input_parameter(is_ir_type(), memory_effect=MemoryEffect.READ)
    dst_device_domain = attribute_parameter(positional=True)
    dst_memory_space = attribute_parameter(default=None)

    @classmethod
    def normalize_attrs(cls, attributes: Mapping[str, object]) -> dict[str, object]:
        attrs = super().normalize_attrs(attributes)
        dst_domain = _require_nonempty_str(attrs["dst_device_domain"], "mem.copy dst_device_domain")
        raw_space = attrs.get("dst_memory_space")
        dst_space = None if raw_space is None else _require_nonempty_str(raw_space, "mem.copy dst_memory_space")
        return {
            **attrs,
            "dst_device_domain": dst_domain,
            "dst_memory_space": dst_space,
        }

    @classmethod
    def infer_effect(cls, inputs: Sequence[Node], attrs: Mapping[str, object]) -> Effect:
        del inputs, attrs
        return PURE

    @classmethod
    def infer_type(cls, inputs: Sequence[Node], attrs: Mapping[str, object]) -> IRType:
        value_type = cls.value.type_of(inputs)
        if not isinstance(value_type, (TensorType, QuantizedTensorType, DistributedType)):
            raise IRSchemaError(
                f"mem.copy requires a TensorType, QuantizedTensorType, or DistributedType, got {value_type!r}."
            )
        return with_device_domain(value_type, str(attrs["dst_device_domain"]))

    @classmethod
    def cost(cls, node: Node) -> OpCost:
        nbytes = tensor_nbytes(node.type)
        if nbytes is None:
            return OpCost.symbolic(notes=("mem.copy",))
        return OpCost.exact(bytes_read=nbytes, bytes_written=nbytes, notes=("mem.copy",))


__all__ = ["MemCopy"]
