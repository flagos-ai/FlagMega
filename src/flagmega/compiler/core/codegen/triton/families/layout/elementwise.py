# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Scalar coordinate mapping for elementwise and vectorized calls."""

from __future__ import annotations

from collections.abc import Mapping
from math import prod

from flagmega.compiler.core.codegen.triton.families.bindings.common import (
    _access_in_result_domain,
    _scalar_local_domain,
    _static_shape,
    _unflattened_coordinates,
)
from flagmega.compiler.core.codegen.triton.layout.physical_access import (
    emit_active_extent,
    emit_global_scalar_offset,
    emit_local_scalar_offset,
    emit_logical_coordinate,
    simplify_active_predicate,
)
from flagmega.errors import CodegenError


def _elementwise_domain(
    abi: Mapping[str, object],
    schedule: object,
    flat_coordinate: str,
) -> dict[str, object]:
    shape = _static_shape(abi, "local_capacity_shape")
    contract = schedule.get("contract", {}) if isinstance(schedule, Mapping) else {}
    if not isinstance(contract, Mapping):
        raise CodegenError("Elementwise vector schedule has no contract mapping.")
    kind = str(contract.get("kind", "scalar"))
    axes = tuple(int(value) for value in contract.get("axes", ()))
    lanes = tuple(int(value) for value in contract.get("lanes", ()))
    abi_lanes = tuple(int(value) for value in abi.get("scalar_lane_shape", ()))
    abi_lane_count = int(abi.get("scalar_lane_count", 1))
    if kind == "scalar":
        if axes or lanes:
            raise CodegenError("Scalar elementwise schedule cannot carry vector axes.")
    elif kind == "axes":
        if len(axes) != len(lanes):
            raise CodegenError("Elementwise vector axes and lanes are inconsistent.")
        if any(axis < 0 or axis >= len(shape) for axis in axes):
            raise CodegenError("Elementwise vector axis is outside the local rank.")
        if any(lane < (1 if abi_lanes else 2) for lane in lanes):
            raise CodegenError("Elementwise vector lanes must be positive (nontrivial for scalar schedules).")
    elif kind == "typed_elements":
        if axes or not abi_lanes or lanes != abi_lanes or any(lane <= 0 for lane in lanes):
            raise CodegenError("Typed element traversal must match the physical vector element lanes without axes.")
    else:
        raise CodegenError(
            f"Elementwise call cannot consume vector schedule kind {kind!r}."
        )
    if abi_lanes:
        if kind not in {"axes", "typed_elements"} or lanes != abi_lanes:
            raise CodegenError(
                "A typed-vector elementwise result must agree with its selected "
                "vector axes/lanes contract."
            )
        scalar = _scalar_local_domain(abi, flat_coordinate, bounded=True)
        return {
            **scalar,
            "logical_capacity": prod(shape) * abi_lane_count,
            "logical_shape": shape,
            "padded_shape": shape,
            "vector_axes": axes,
        }
    padded = list(shape)
    from flagmega.ir.types.vector_storage import axis_lane_products
    for axis, lane in axis_lane_products(lanes, axes).items():
        padded[axis] = ((padded[axis] + lane - 1) // lane) * lane
    padded_shape = tuple(padded)
    local_coordinates = _unflattened_coordinates(
        padded_shape, flat_coordinate
    )
    active = " & ".join(
        f"(({coordinate}) < ({emit_active_extent(abi, axis)}))"
        for axis, coordinate in enumerate(local_coordinates)
    ) or "True"
    logical_coordinates = tuple(
        emit_logical_coordinate(abi, axis, local_coordinates)
        for axis in range(len(shape))
    )
    capacity = prod(padded_shape)
    bounded_vars = {flat_coordinate: capacity}
    return {
        "capacity": capacity,
        "bounded_vars": bounded_vars,
        "logical_capacity": prod(shape),
        "logical_shape": shape,
        "padded_shape": padded_shape,
        "vector_axes": axes,
        "local_coordinates": local_coordinates,
        "logical_coordinates": logical_coordinates,
        "active": simplify_active_predicate(active, bounded_vars=bounded_vars, _truncating=True),
    }


def _elementwise_operand_access(
    operand_abi: Mapping[str, object],
    result_abi: Mapping[str, object],
    domain: Mapping[str, object],
    raw: Mapping[str, object],
    *,
    operand: str = 'value',
) -> tuple[str, str]:
    """Map one scalar element of the result domain to an operand layout."""

    result_lanes = tuple(int(value) for value in result_abi.get("scalar_lane_shape", ()))
    operand_lanes = tuple(int(value) for value in operand_abi.get("scalar_lane_shape", ()))
    packing = raw.get('semantic_attrs', {}).get(f'{operand}_pack')
    output = raw.get('semantic_attrs', {}).get('result_unpack')
    if output is not None:
        return _result_lane_operand_access(operand_abi, result_abi, domain, packing, output)
    if packing is not None:
        return _packed_operand_access(operand_abi, result_abi, domain, packing)
    if result_lanes == operand_lanes:
        return (
            _access_in_result_domain(
                operand_abi,
                result_abi,
                domain,
                lane_coordinate=domain.get("lane_coordinate"),
            ),
            "True",
        )
    raise CodegenError("Elementwise input and output lanes must agree or name a packing contract.")


def _result_lane_operand_access(operand_abi, result_abi, domain, packing, output):
    """Invert the arithmetic result's lane expansion for this input read."""
    from flagmega.ir.ops.math.vectorized_binary import operand_pack_axes
    from flagmega.ir.types.vector_storage import axis_lane_products
    shape = _static_shape(result_abi, 'local_capacity_shape')
    lanes = tuple(output['lanes'])
    axes = operand_pack_axes(output, len(shape))
    products = axis_lane_products(lanes, axes)
    trailing = tuple(result_abi.get('scalar_lane_shape', ()))
    working_lanes = (*lanes, *trailing)
    working_shape = tuple((extent + products.get(axis, 1) - 1) // products.get(axis, 1)
                          for axis, extent in enumerate(shape))

    def contract(coordinates):
        coordinates = list(coordinates)
        components = ['0'] * len(lanes)
        for index in reversed(range(len(lanes))):
            axis, lane = axes[index], lanes[index]
            components[index] = f'(({coordinates[axis]}) % {lane})'
            coordinates[axis] = f'(({coordinates[axis]}) // {lane})'
        return tuple(coordinates), components

    local, components = contract(domain['local_coordinates'])
    logical, _ = contract(domain['logical_coordinates'])
    if trailing:
        components.extend(_lane_components(domain.get('lane_coordinate') or '0', trailing))
    lane_coordinate = _flatten_lane_components(components, working_lanes)
    working_domain = {**domain, 'local_coordinates': local, 'logical_coordinates': logical,
                      'lane_coordinate': lane_coordinate}
    # This is a declared arithmetic coordinate representation, not a physical
    # buffer ABI. Reads below always address the actual operand storage ABI.
    representation = {'local_capacity_shape': working_shape, 'scalar_lane_shape': working_lanes}
    if packing is not None:
        return _packed_operand_access(operand_abi, representation, working_domain, packing)
    if (_static_shape(operand_abi, 'local_capacity_shape') != working_shape
            or tuple(operand_abi.get('scalar_lane_shape', ())) != working_lanes):
        raise CodegenError('Arithmetic result lane access disagrees with the operand representation.')
    active = ' & '.join(f'(({coordinate}) < ({emit_active_extent(operand_abi, axis)}))'
                        for axis, coordinate in enumerate(local)) or 'True'
    bounds = domain.get("bounded_vars")
    offset = (emit_global_scalar_offset(operand_abi, logical, lane_coordinate=lane_coordinate, bounded_vars=bounds)
              if str(operand_abi.get('coordinate_space')) == 'canonical_global' else
              emit_local_scalar_offset(operand_abi, local, lane_coordinate=lane_coordinate, bounded_vars=bounds))
    return offset, simplify_active_predicate(active, bounded_vars=bounds, _truncating=True)


def _packed_operand_access(operand_abi, result_abi, domain, packing):
    """Read a packed arithmetic operand directly from its declared storage."""
    from flagmega.ir.ops.math.vectorized_binary import operand_pack_axes
    from flagmega.ir.types.vector_storage import axis_lane_products
    operand_shape = _static_shape(operand_abi, 'local_capacity_shape')
    result_shape = _static_shape(result_abi, 'local_capacity_shape')
    operand_lanes = tuple(operand_abi.get('scalar_lane_shape', ()))
    result_lanes = tuple(result_abi.get('scalar_lane_shape', ()))
    lanes = tuple(packing['lanes'])
    axes = operand_pack_axes(packing, len(result_shape))
    products = axis_lane_products(lanes, axes)
    pads = tuple(packing.get('padding', {}).get('pad_end', (0,) * len(result_shape)))
    if (len(operand_shape) != len(result_shape) or result_lanes != (*lanes, *operand_lanes)
            or len(pads) != len(result_shape)
            or any(not source <= target * products.get(axis, 1) <= source + pads[axis]
                   for axis, (source, target) in enumerate(zip(operand_shape, result_shape, strict=True)))):
        raise CodegenError('Vectorized binary operand packing disagrees with its physical ABI.')
    flat_lane = domain.get('lane_coordinate')
    if not isinstance(flat_lane, str):
        raise CodegenError('Packed binary result has no scalar lane coordinate.')
    components = _lane_components(flat_lane, result_lanes)
    packed_components = components[:len(lanes)]

    def expand(coordinates):
        coordinates = list(coordinates)
        for axis, lane, component in zip(axes, lanes, packed_components, strict=True):
            coordinates[axis] = f'(({coordinates[axis]}) * {lane} + ({component}))'
        return tuple(coordinates)

    local = expand(domain['local_coordinates'])
    operand_lane = (_flatten_lane_components(list(components[len(lanes):]), operand_lanes)
                    if operand_lanes else None)
    active = ' & '.join(f'(({coordinate}) < ({emit_active_extent(operand_abi, axis)}))'
                        for axis, coordinate in enumerate(local)) or 'True'
    bounds = domain.get("bounded_vars")
    if str(operand_abi.get('coordinate_space')) == 'canonical_global':
        offset = emit_global_scalar_offset(operand_abi, expand(domain['logical_coordinates']),
                                          lane_coordinate=operand_lane, bounded_vars=bounds)
    else:
        offset = emit_local_scalar_offset(operand_abi, local, lane_coordinate=operand_lane, bounded_vars=bounds)
    return offset, simplify_active_predicate(active, bounded_vars=bounds, _truncating=True)


def _lane_components(flat: str, lanes: tuple[int, ...]) -> tuple[str, ...]:
    values: list[str] = []
    for index, lane in enumerate(lanes):
        suffix = prod(lanes[index + 1 :], start=1)
        values.append(
            f"(({flat}) % {lane})"
            if suffix == 1
            else f"((({flat}) // {suffix}) % {lane})"
        )
    return tuple(values)


def _flatten_lane_components(
    components: list[str], lanes: tuple[int, ...]
) -> str:
    terms = []
    for index, component in enumerate(components):
        stride = prod(lanes[index + 1 :], start=1)
        terms.append(component if stride == 1 else f"({component}) * {stride}")
    return " + ".join(terms) if terms else "0"
