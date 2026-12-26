# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Types."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from flagmega.errors import IRVerificationError
from flagmega.ir import Function, IRModule, Node, TupleType
from flagmega.ir.types import VectorType, data_type_to_data
from flagmega.ir.types.distributed_inference import tensor_of


@dataclass(frozen=True)
class _InputLayout:
    index: int
    parameter_id: str
    packed_type: object
    pack_attrs: dict[str, object]
    pack_ids: frozenset[str]
    logical_type: object
    restore_attrs: dict[str, object]
    transform_op: str = "tensors.pack"
    restore_op: str = "tensors.unpack"
    view_pack_ids: frozenset[str] = frozenset()


@dataclass(frozen=True)
class _OutputLayout:
    index: int
    unpack_id: str | None
    packed_id: str
    logical_type: object
    packed_type: object
    unpack_attrs: dict[str, object]
    pack_attrs: dict[str, object]
    source_id: str
    source_pack: bool = False
    restore_at_caller: bool = True
    source_op: str = "tensors.pack"
    restore_op: str = "tensors.unpack"


@dataclass(frozen=True)
class _FunctionLayout:
    function: Function
    inputs: dict[int, _InputLayout]
    outputs: dict[int, _OutputLayout]
    candidate_id: str = "internal"
    is_identity: bool = False


def _result_type_after_layout(module: IRModule, layout: _FunctionLayout):
    fields = tuple(
        layout.outputs[index].packed_type
        if index in layout.outputs else module.node_map[output].type
        for index, output in enumerate(layout.function.outputs)
    )
    return fields[0] if len(fields) == 1 else TupleType(fields)


def _unpack_attrs_from_pack(attrs: Mapping[str, object]) -> dict[str, object]:
    if "axes" in attrs:
        return {"axes": tuple(int(value) for value in attrs["axes"])}
    return {"axis": int(attrs["axis"])}


def _pack_attrs_from_unpack(unpack: Node, packed: Node) -> dict[str, object]:
    packed_tensor = tensor_of(packed.type)
    if not isinstance(packed_tensor.dtype, VectorType):
        raise IRVerificationError(
            f"Boundary Unpack {unpack.id!r} does not consume a VectorType.",
            node_id=unpack.id,
        )
    if "axes" in unpack.attrs:
        axes = tuple(int(value) for value in unpack.attrs["axes"])
        lanes = packed_tensor.dtype.lanes[:len(axes)]
        return {"lanes": lanes, "axes": axes}
    return {
        "lanes": packed_tensor.dtype.lanes,
        "axis": int(unpack.attrs["axis"]),
    }


def _inverse_transform(
    transform: Node,
    source: Node,
) -> tuple[str, dict[str, object]]:
    if transform.op == "tensors.pack":
        return "tensors.unpack", _unpack_attrs_from_pack(transform.attrs)
    if transform.op == "tensors.unpack":
        return "tensors.pack", _pack_attrs_from_unpack(transform, source)
    if transform.op == "tensors.permute":
        axes = tuple(int(value) for value in transform.attrs["axes"])
        inverse = [0] * len(axes)
        for output_axis, input_axis in enumerate(axes):
            inverse[input_axis] = output_axis
        return "tensors.permute", {"axes": tuple(inverse)}
    if transform.op == "tensors.bitcast":
        return "tensors.bitcast", {
            "dtype": data_type_to_data(tensor_of(source.type).dtype)
        }
    raise IRVerificationError(
        f"Unsupported function-boundary transform {transform.op!r}.",
        node_id=transform.id,
    )


def _layout_key(layout: _FunctionLayout):
    if layout.is_identity:
        return ("identity",)
    return (
        tuple(
            (
                index,
                item.packed_type,
                item.transform_op,
                _attrs_key(item.pack_attrs),
            )
            for index, item in sorted(layout.inputs.items())
        ),
        tuple(
            (
                index,
                item.logical_type,
                item.packed_type,
                item.source_op,
                _attrs_key(item.pack_attrs),
                item.restore_op,
                item.source_pack,
                item.restore_at_caller,
            )
            for index, item in sorted(layout.outputs.items())
        ),
    )


def _attrs_key(attrs: Mapping[str, object]):
    return tuple(
        (key, _freeze_attr(value))
        for key, value in sorted(attrs.items())
    )


def _freeze_attr(value):
    if isinstance(value, Mapping):
        return tuple(
            (key, _freeze_attr(item)) for key, item in sorted(value.items())
        )
    if isinstance(value, (tuple, list)):
        return tuple(_freeze_attr(item) for item in value)
    return value
