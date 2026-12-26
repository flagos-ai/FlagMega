# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Qkv layout."""

from __future__ import annotations

from dataclasses import dataclass
from math import prod

from flagmega.errors import IRVerificationError
from flagmega.ir import DistributedType, Function, IRType, Node, TensorType, local_shape, logical_type
from flagmega.ir.ops.core import get_definition
from flagmega.ir.tir import PrimFunction
from flagmega.ir.types import VectorType

PackedQKVParallelLinear = get_definition("ftt.packed_qkv_parallel_linear")


RMSPackedQKVParallelLinear = get_definition("ftt.rms_packed_qkv_parallel_linear")


_PACKED_QKV_FUSED_RHS = {
    "ftt.packed_qkv_parallel_linear": "ftt.packed_qkv_parallel_linear_fused_rhs",
    "ftt.rms_packed_qkv_parallel_linear": "ftt.rms_packed_qkv_parallel_linear_fused_rhs",
}


_PACKED_QKV = {
    "ftt.packed_qkv_parallel_linear": PackedQKVParallelLinear,
    "ftt.rms_packed_qkv_parallel_linear": RMSPackedQKVParallelLinear,
}


def _input_index(parameter) -> int:
    if parameter.input_index is None:  # pragma: no cover - decorator invariant.
        raise RuntimeError(f"Unbound ParameterInfo {parameter!r}.")
    return parameter.input_index


_Q_WEIGHT_INDEX = _input_index(PackedQKVParallelLinear.q_weight)


_K_WEIGHT_INDEX = _input_index(PackedQKVParallelLinear.k_weight)


_V_WEIGHT_INDEX = _input_index(PackedQKVParallelLinear.v_weight)


_WEIGHT_INDICES = (_Q_WEIGHT_INDEX, _K_WEIGHT_INDEX, _V_WEIGHT_INDEX)


@dataclass(frozen=True)
class _KernelPlan:
    function: PrimFunction
    fused_type: TensorType
    source_types: tuple[IRType, IRType, IRType]
    projection_n_capacities: tuple[int, int, int]


@dataclass(frozen=True)
class _ParameterGroup:
    q_index: int
    k_index: int
    v_index: int
    source_types: tuple[IRType, IRType, IRType]
    materialization_types: tuple[IRType, IRType, IRType]
    fused_type: TensorType
    fused_parameter: Node

    @property
    def indices(self) -> tuple[int, int, int]:
        return self.q_index, self.k_index, self.v_index


@dataclass(frozen=True)
class _CallGroup:
    q_index: int
    k_index: int
    v_index: int
    source_types: tuple[IRType, IRType, IRType]
    materialization_types: tuple[IRType, IRType, IRType]
    fused_type: TensorType

    @property
    def indices(self) -> tuple[int, int, int]:
        return self.q_index, self.k_index, self.v_index


@dataclass
class _FunctionPlan:
    function: Function
    parameter_groups: dict[tuple[int, int, int], _ParameterGroup]
    call_groups: dict[str, tuple[_CallGroup, ...]]
    allowed_parameter_uses: set[tuple[str, int]]
    parameter_adapters: set[str]
    allowed_adapter_uses: set[tuple[str, int]]


def _plain_tensor(value_type, owner):
    value = logical_type(value_type)
    if not isinstance(value, TensorType):
        raise IRVerificationError(
            f"Packed-QKV {owner} weight must be tensor-like, got "
            f"{type(value_type).__name__}."
        )
    return value


def _fused_weight_type(source_types, owner):
    logical_types = tuple(_plain_tensor(value, owner) for value in source_types)
    if any(value.rank != 2 for value in logical_types):
        raise IRVerificationError(
            f"Packed-QKV {owner} weights must be rank 2."
        )
    first = logical_types[0]
    if any(
        value.dtype != first.dtype
        or value.layout != first.layout
        or value.shape[0] != first.shape[0]
        for value in logical_types[1:]
    ):
        raise IRVerificationError(
            f"Packed-QKV {owner} weights require one dtype, layout, and K capacity."
        )
    distributed = tuple(isinstance(value, DistributedType) for value in source_types)
    if any(distributed) and not all(distributed):
        raise IRVerificationError(
            f"Packed-QKV {owner} cannot mix distributed and local weights."
        )
    if all(distributed):
        values = tuple(value for value in source_types if isinstance(value, DistributedType))
        if any(
            value.placement != values[0].placement or value.partial is not None
            for value in values
        ):
            raise IRVerificationError(
                f"Packed-QKV {owner} distributed weights require one placement without partial values."
            )
        local_shapes = tuple(local_shape(value) for value in values)
        if any(
            len(shape) != 2
            or shape[0] != local_shapes[0][0]
            or not shape[1].is_fixed
            for shape in local_shapes
        ):
            raise IRVerificationError(
                f"Packed-QKV {owner} distributed weights require compatible fixed local capacities."
            )
        owners = prod(values[0].placement.hierarchy)
        return TensorType(
            first.dtype,
            (
                owners,
                local_shapes[0][0],
                sum(shape[1].fixed_value for shape in local_shapes),
            ),
            first.layout,
        )
    if any(not value.shape[1].is_fixed for value in logical_types):
        raise IRVerificationError(
            f"Packed-QKV {owner} weights require fixed projection capacities."
        )
    return TensorType(
        first.dtype,
        (first.shape[0], sum(value.shape[1].fixed_value for value in logical_types)),
        first.layout,
    )


def fused_weight_n_shares(source_types):
    """How many distinct N shares a fused packed-QKV weight divides into.

    Materialising the owner axis in :func:`_fused_weight_type` turns a
    ``DistributedType`` into a plain one, so this is the last point that can
    see how N was split.  Whoever packs the fused bytes needs the count: the
    sources only divide along N, and owners differing solely along the
    placement's other axes share one N share.  Concatenating along the
    logical N axis instead produces the same elements in a different order,
    which permutation-invariant checks cannot distinguish.

    After the K-major permute the packed layout is ``(k_groups, n_groups)``,
    so axis 1 carries N.
    """
    values = tuple(value for value in source_types if isinstance(value, DistributedType))
    if len(values) != len(source_types) or not values:
        return None
    placement = values[0].placement
    hierarchy = tuple(int(value) for value in placement.hierarchy)
    policies = tuple(values[0].axis_policies)
    if len(policies) < 2:
        return None
    shares = 1
    for stage in getattr(policies[1], "stages", ()):
        for axis in getattr(stage, "hierarchy_axes", ()):
            if 0 <= int(axis) < len(hierarchy):
                shares *= hierarchy[int(axis)]
    return shares if shares > 1 else None


def _projection_n_capacity(value_type, owner):
    value = logical_type(value_type)
    if not isinstance(value, TensorType) or value.rank < 1 or not value.shape[-1].is_fixed:
        raise IRVerificationError(
            f"Packed-QKV @{owner} outputs require fixed packed N capacity."
        )
    lanes = prod(value.dtype.lanes) if isinstance(value.dtype, VectorType) else 1
    return value.shape[-1].fixed_value * lanes
