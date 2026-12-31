# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Triton operand bindings."""

from __future__ import annotations

from collections.abc import Mapping
from math import prod

from flagmega.abi.package.dim_format import emit_dimension
from flagmega.compiler.core.codegen.triton.layout.physical_access import (
    emit_active_extent,
    emit_buffer_pointer,
    emit_local_scalar_offset,
    emit_logical_coordinate,
)
from flagmega.errors import CodegenError
from flagmega.ir import Dimension
from flagmega.ir.types.dim_expr import dim, iter_dim_vars


def _parameter(raw, group: str, formal: str) -> Mapping[str, object]:
    values = raw.get(group)
    if not isinstance(values, (tuple, list)):
        raise CodegenError(f"TIR call has no {group!r} parameter list.")
    matched = tuple(
        value
        for value in values
        if isinstance(value, Mapping) and str(value.get("formal")) == formal
    )
    if len(matched) != 1:
        raise CodegenError(
            f"TIR call requires exactly one {group} formal {formal!r}."
        )
    return matched[0]


def _buffer(
    raw,
    group: str,
    formal: str,
    index: int = 0,
) -> Mapping[str, object]:
    parameter = _parameter(raw, group, formal)
    buffers = parameter.get("buffers")
    if not isinstance(buffers, (tuple, list)):
        raise CodegenError(f"TIR call formal {formal!r} has no buffer bindings.")
    try:
        binding = buffers[index]
    except IndexError as error:
        raise CodegenError(
            f"TIR call formal {formal!r} has no buffer field {index}."
        ) from error
    if not isinstance(binding, Mapping) or not isinstance(binding.get("abi"), Mapping):
        raise CodegenError(f"TIR call formal {formal!r} has an invalid buffer ABI.")
    if not isinstance(binding.get("runtime_argument"), str):
        raise CodegenError(f"TIR call formal {formal!r} has no runtime argument.")
    return binding


def _buffer_from_formals(
    raw,
    group: str,
    formals: tuple[str, ...],
    index: int = 0,
) -> Mapping[str, object]:
    """Resolve the one family ABI formal present at a call site.

    A kernel family may implement multiple semantic operations whose
    ``ParameterInfo`` names differ (for example, MatMul uses ``rhs`` while
    PackedDenseMatMul uses ``weight``).  The selected call ABI is authoritative;
    branching on the semantic op duplicates that schema and breaks as soon as
    another operation lowers to the same family.
    """

    values = raw.get(group)
    if not isinstance(values, (tuple, list)):
        raise CodegenError(f"TIR call has no {group!r} parameter list.")
    available = {
        str(value.get("formal"))
        for value in values
        if isinstance(value, Mapping)
    }
    matched = tuple(formal for formal in formals if formal in available)
    if len(matched) != 1:
        raise CodegenError(
            f"TIR call requires exactly one {group} formal from {formals!r}; "
            f"found {matched!r}."
        )
    return _buffer(raw, group, matched[0], index)


def _buffers(raw, group: str, formal: str) -> tuple[Mapping[str, object], ...]:
    parameter = _parameter(raw, group, formal)
    values = parameter.get("buffers")
    if not isinstance(values, (tuple, list)) or not values:
        raise CodegenError(f"TIR call formal {formal!r} has no buffer bindings.")
    result = tuple(values)
    if any(
        not isinstance(binding, Mapping)
        or not isinstance(binding.get("abi"), Mapping)
        or not isinstance(binding.get("runtime_argument"), str)
        for binding in result
    ):
        raise CodegenError(f"TIR call formal {formal!r} has an invalid buffer ABI.")
    return result


def _flattened_buffers(raw, group: str) -> tuple[Mapping[str, object], ...]:
    parameters = raw.get(group)
    if not isinstance(parameters, (tuple, list)) or not parameters:
        raise CodegenError(f"TIR call has no {group!r} buffer bindings.")
    result: list[Mapping[str, object]] = []
    for parameter in parameters:
        if not isinstance(parameter, Mapping):
            raise CodegenError("TIR call parameter binding must be a mapping.")
        values = parameter.get("buffers")
        if not isinstance(values, (tuple, list)) or not values:
            raise CodegenError(
                f"TIR call {group} formal {parameter.get('formal')!r} has no "
                "buffer bindings."
            )
        for binding in values:
            if (
                not isinstance(binding, Mapping)
                or not isinstance(binding.get("abi"), Mapping)
                or not isinstance(binding.get("runtime_argument"), str)
            ):
                raise CodegenError(
                    f"TIR call {group} formal {parameter.get('formal')!r} has "
                    "an invalid buffer ABI."
                )
            result.append(binding)
    return tuple(result)


def _pointer(binding: Mapping[str, object]) -> str:
    return emit_buffer_pointer(
        binding["abi"],
        str(binding["runtime_argument"]),
    )


def _logical_dimensions(abi):
    data = abi.get("logical_shape_data")
    if data is not None:
        return tuple(Dimension.from_data(axis) for axis in data)
    return tuple(dim(axis) for axis in abi["logical_shape"])


def bind_active_shape(abi, names):
    """Project typed active extents into the device wrapper's scalar namespace."""
    data = abi.get("active_shape_data")
    if data is None:
        return abi
    shape = tuple(Dimension.from_data(value) for value in data)
    expressions = []
    for value in shape:
        symbols = {v.symbol: names.get(v.symbol, v.symbol) for v in iter_dim_vars(value)}
        expressions.append(emit_dimension(value, symbols=symbols))
    return {**abi, "active_shape_expressions": tuple(expressions)}


def _active_prefix_size(abi, end, *, scale=1):
    """Loop over the active prefix while retaining compile-time inner strides."""
    capacity = _static_shape(abi, "local_capacity_shape")[:end]
    shape = _logical_dimensions(abi)[:end]
    if not shape or shape[0].is_fixed or any(not axis.is_fixed for axis in shape[1:]):
        return prod(capacity) * scale
    inner = prod(capacity[1:]) * scale
    extent = emit_active_extent(abi, 0)
    return f"({extent}) * {inner}" if inner != 1 else extent


def _static_shape(abi: Mapping[str, object], key: str) -> tuple[int, ...]:
    try:
        values = tuple(int(value) for value in abi[key])
    except (KeyError, TypeError, ValueError) as error:
        raise CodegenError(f"TIR renderer requires a static {key}.") from error
    return values


def _next_power_of_two(value: int) -> int:
    return 1 << (value - 1).bit_length()


def _unflattened_coordinates(shape: tuple[int, ...], flat: str) -> tuple[str, ...]:
    result = []
    for axis, extent in enumerate(shape):
        inner = prod(shape[axis + 1 :], start=1)
        coordinate = flat if inner == 1 else f"(({flat}) // {inner})"
        if axis:
            coordinate = f"(({coordinate}) % {extent})"
        result.append(coordinate)
    return tuple(result)


def _flatten_leading_logical_row(
    global_shape: tuple[int, ...], logical_coordinates: tuple[str, ...]
) -> str:
    """Flatten the leading (non-last) logical coordinates into a single global
    row index, matching a token-replicated per-owner partials workspace whose
    row dimension counts the flattened leading extents of the logical shape."""
    leading = global_shape[:-1]
    terms = []
    stride = 1
    for axis in range(len(leading) - 1, -1, -1):
        if leading[axis] != 1:
            terms.append(f"(({logical_coordinates[axis]}) * {stride})")
        stride *= leading[axis]
    return " + ".join(terms) if terms else "0"


def _contiguous_vector_strides(binding):
    abi = binding["abi"]
    *outer, inner = (int(stride) for stride in abi["scalar_storage_strides"])
    lanes = int(abi.get("scalar_lane_count", 1))
    if lanes > 1 and inner != lanes:
        raise CodegenError("Whole-head decode requires contiguous scalar lanes in packed tensors.")
    return (*outer, inner // lanes)


def _semantic_weight_block_shape(
    raw: Mapping[str, object],
    *,
    scales: tuple[Mapping[str, object], ...],
    global_n: int,
    global_k: int,
    owner: str,
) -> tuple[int, int]:
    """Read block-scale geometry from the semantic weight-format contract."""

    attrs = raw.get("semantic_attrs", {})
    if not isinstance(attrs, Mapping):
        raise CodegenError(f"{owner} semantic attributes must be a mapping.")
    values = []
    for name in ("weight_block_n", "weight_block_k"):
        value = attrs.get(name)
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise CodegenError(f"{owner} requires a positive semantic {name}.")
        values.append(value)
    block_n, block_k = values
    expected = (
        (global_n + block_n - 1) // block_n,
        (global_k + block_k - 1) // block_k,
    )
    for scale in scales:
        actual = _static_shape(scale, "logical_shape")
        if actual != expected:
            raise CodegenError(
                f"{owner} block-scale tensor shape {actual} does not match "
                f"semantic groups {expected}."
            )
    return block_n, block_k


def _scalar_logical_axis_extent(abi: Mapping[str, object], axis: int) -> int:
    shape = _logical_dimensions(abi)
    index = axis if axis >= 0 else len(shape) + axis
    if not shape[index].is_fixed:
        raise CodegenError("This renderer requires a fixed scalar feature extent.")
    lane_count = int(abi.get("scalar_lane_count", 1))
    return shape[index].fixed_value * lane_count


def _scalar_last_axis_domain(
    abi: Mapping[str, object],
    scalar_coordinate: str,
    *,
    owner: str,
    row_coordinate: str | None = None,
) -> dict[str, object]:
    """Describe one scalarized row of a possibly-vector physical tensor."""

    shape = _static_shape(abi, "local_capacity_shape")
    if not shape or (row_coordinate is None and prod(shape[:-1], start=1) != 1):
        raise CodegenError(f"{owner} requires exactly one owner-local row.")
    lane_count = int(abi.get("scalar_lane_count", 1))
    if lane_count <= 0:
        raise CodegenError(f"{owner} has an invalid scalar lane count.")
    physical = (
        scalar_coordinate
        if lane_count == 1
        else f"(({scalar_coordinate}) // {lane_count})"
    )
    lane = (
        None
        if lane_count == 1
        else f"(({scalar_coordinate}) % {lane_count})"
    )
    row_coordinates = (tuple("0" for _ in shape[:-1]) if row_coordinate is None else
                       _unflattened_coordinates(shape[:-1], row_coordinate))
    coordinates = (*row_coordinates, physical)
    zero_coordinates = tuple("0" for _ in shape)
    distributed = abi.get("distributed_type")
    if isinstance(distributed, Mapping):
        placement = distributed.get("placement")
        hierarchy = (
            placement.get("hierarchy")
            if isinstance(placement, Mapping)
            else None
        )
        mesh_rank = len(hierarchy) if isinstance(hierarchy, (tuple, list)) else 2
    else:
        mesh_rank = 2
    zero_shards = tuple("0" for _ in range(mesh_rank))
    active_extents = tuple(
        emit_active_extent(abi, axis) for axis in range(len(shape))
    )
    active_terms = [
        f"({coordinate} < ({active_extents[axis]}))"
        for axis, coordinate in enumerate(row_coordinates)
    ]
    active_terms.append(
        f"(({physical}) < ({active_extents[-1]}))"
    )
    logical_physical = emit_logical_coordinate(
        abi, len(shape) - 1, coordinates
    )
    global_scalar = (
        logical_physical
        if lane_count == 1
        else f"(({logical_physical}) * {lane_count} + ({lane}))"
    )
    return {
        "capacity": shape[-1] * lane_count,
        "active": " & ".join(active_terms),
        "owner_active": " & ".join(active_terms[:-1]) or "True",
        "physical_active_extent": active_extents[-1],
        "lane_count": lane_count,
        "offset": emit_local_scalar_offset(
            abi, coordinates, lane_coordinate=lane
        ),
        # Split an affine distributed access into an owner base, computed once
        # by the caller, and an owner-local offset suitable for a value-only
        # inner-stage ABI. Contiguous and block-cyclic SBP coordinate
        # expressions keep shard and local terms additive by contract.
        "owner_base_offset": emit_local_scalar_offset(
            abi,
            zero_coordinates,
            lane_coordinate="0" if lane_count != 1 else None,
        ),
        "local_offset": emit_local_scalar_offset(
            abi,
            coordinates,
            lane_coordinate=lane,
            shard_coordinates=zero_shards,
        ),
        "global_scalar": global_scalar,
    }


def _bounded_vector_tile(value: object, capacity: int, *, name: str) -> int:
    """Fit a power-of-two Triton vector to a statically bounded local domain.

    Implementation parameters describe the largest vector the kernel may use.
    Materializing a larger vector than the entire local domain only increases
    register pressure; transcendental kernels can otherwise spill even when
    all but a handful of lanes are masked.
    """

    if isinstance(value, bool):
        raise CodegenError(f"{name} must be an integer positive power of two.")
    try:
        requested = int(value)
    except (TypeError, ValueError) as error:
        raise CodegenError(f"{name} must be an integer.") from error
    if requested <= 0 or requested & (requested - 1):
        raise CodegenError(f"{name} must be a positive power of two.")
    if capacity <= 0:
        raise CodegenError(f"{name} requires a positive local capacity.")
    capacity_tile = 1 << (int(capacity) - 1).bit_length()
    return min(requested, capacity_tile)


def _scalar_expression(binding: Mapping[str, object]) -> str:
    value = binding.get("runtime_argument")
    if not isinstance(value, str):
        raise CodegenError("TIR scalar binding has no runtime expression.")
    abi = binding["abi"]
    if abi.get("storage") == "scalar":
        return value
    if not _static_shape(abi, "logical_shape") and int(abi["scalar_lane_count"]) == 1:
        offset = emit_local_scalar_offset(abi, ())
        return f"tl.load({_pointer(binding)} + ({offset}))"
    raise CodegenError(f"TIR formal {binding.get('formal')!r} is not a rank-zero ABI value.")


def _triton_dtype(dtype: str) -> str:
    try:
        return {
            "bfloat16": "tl.bfloat16",
            "float8_e4m3fn": "tl.float8e4nv",
            "float8_e5m2": "tl.float8e5",
            "float16": "tl.float16",
            "float32": "tl.float32",
            "int8": "tl.int8",
            "int16": "tl.int16",
            "int32": "tl.int32",
            "int64": "tl.int64",
            "uint8": "tl.uint8",
            "uint16": "tl.uint16",
            "uint32": "tl.uint32",
            "uint64": "tl.uint64",
        }[dtype]
    except KeyError as error:
        raise CodegenError(
            f"Elementwise cast has unsupported Triton dtype {dtype!r}."
        ) from error
