# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Triton native views."""

from __future__ import annotations

from collections.abc import Mapping
from math import prod

from flagmega.compiler.core.codegen.triton.layout.operand_bindings import (
    _buffers,
    _logical_dimensions,
    _pointer,
    _static_shape,
)
from flagmega.compiler.core.codegen.triton.layout.physical_access import emit_active_extent
from flagmega.errors import CodegenError
from flagmega.ir.types.dim_expr import dim


def _native_view_bounds(shape, abi, dim_bounds, *, label, name):
    from flagmega.ir.types.dim_expr import Dimension, DimVar

    active_shape = tuple(map(str, shape))
    if shape and isinstance(shape[0], Dimension) and not shape[0].is_fixed:
        logical_shape = tuple(map(dim, shape))
        tokens = shape[0]
        if (
            not isinstance(tokens, DimVar)
            or tokens.minimum is None
            or tokens.maximum is None
            or tokens.minimum < 0
            or tokens.minimum > tokens.maximum
            or any(not axis.is_fixed for axis in logical_shape[1:])
        ):
            raise CodegenError(f"{label} requires the same bounded active token prefix for {name!r}.")
        bounds = (tokens.minimum, tokens.maximum)
        existing = dim_bounds.get(tokens.symbol)
        if existing is not None and existing != bounds:
            raise CodegenError(f"{label} has inconsistent bounds for runtime dimension {tokens.symbol!r}.")
        dim_bounds[tokens.symbol] = bounds
        static_shape = (tokens.maximum, *(axis.fixed_value for axis in logical_shape[1:]))
        if (
            _logical_dimensions(abi) != logical_shape
            or tuple(Dimension.from_data(axis) for axis in abi.get("active_shape_data", ())) != logical_shape
        ):
            raise CodegenError(f"{label} requires the same bounded active token prefix for {name!r}.")
        return static_shape, (emit_active_extent(abi, 0), *active_shape[1:]), tokens.symbol
    static_shape = tuple(axis.fixed_value if isinstance(axis, Dimension) else axis for axis in shape)
    return static_shape, active_shape, None


def _native_view_linear_offset(abi, *, label, name, alignment, has_view):
    linear = abi.get("pool_byte_offset_linear")
    if linear is None:
        return None, 0
    if (
        has_view
        or (abi.get("storage") not in {"rdata", "workspace"} and not abi.get("pooled", False))
        or not isinstance(linear, Mapping)
    ):
        raise CodegenError(f"{label} requires a valid pooled affine byte offset for {name!r}.")
    symbol = linear.get("symbol")
    stride = linear.get("stride_bytes")
    if (
        not isinstance(symbol, str)
        or not symbol.isidentifier()
        or type(stride) is not int
        or stride < 0
        or stride % alignment
    ):
        raise CodegenError(f"{label} requires an aligned non-negative linear byte offset for {name!r}.")
    return (symbol, stride) if stride else (None, 0)


def _native_view_layer_slice(abi, binding, *, label, name, alignment, layer_slices, nbytes, size_symbol):
    from flagmega.ir.types.dim_expr import Dimension, DimVar

    view = abi.get("view_byte_offset")
    if view is None:
        return 0
    variables = tuple(abi.get("offset_bindings", ()))
    expression = Dimension.from_data(view)
    variable = next((term for term in getattr(expression, "operands", ()) if isinstance(term, DimVar)), None)
    address_arguments = binding.get("address_arguments", ())
    if (
        name not in layer_slices
        or abi["storage"] != "parameter"
        or size_symbol is not None
        or variable is None
        or variables != (variable.symbol,)
        or variable.minimum != 0
        or variable.maximum is None
        or expression != variable * nbytes
        or len(address_arguments) != 1
        or nbytes % alignment
    ):
        raise CodegenError(f"{label} requires a complete bounded layer slice for {name!r}.")
    return variable.maximum * nbytes


def _native_views_overlap(lhs, rhs, dim_bounds):
    base, sym_a, s0_a, s1_a, e0_a, e1_a = lhs
    other_base, sym_b, s0_b, s1_b, e0_b, e1_b = rhs
    if base != other_base:
        return False
    if sym_a is None and sym_b is None:
        return s0_a < e0_b and s0_b < e0_a
    if sym_a is not None and sym_b is not None and sym_a != sym_b:
        return True
    symbol = sym_a or sym_b
    bounds = dim_bounds.get(symbol)
    if bounds is None:
        a_before_b = e0_a <= s0_b and e1_a <= s1_b
        b_before_a = e0_b <= s0_a and e1_b <= s1_a
        return not (a_before_b or b_before_a)
    lo, hi = bounds
    a_before_b = e0_a + e1_a * lo <= s0_b + s1_b * lo and e0_a + e1_a * hi <= s0_b + s1_b * hi
    b_before_a = e0_b + e1_b * lo <= s0_a + s1_a * lo and e0_b + e1_b * hi <= s0_a + s1_a * hi
    return not (a_before_b or b_before_a)


def _checked_native_views(raw, specs, *, writable, label, alignment, layer_slices=(), exact_aliases=(),
                          state_aliases=True, state_alias_input="state"):
    """Prove the complete, single-owner physical views used by the native grids."""
    from flagmega.ir import VectorType

    ranges = {}
    pointers = {}
    dim_bounds = {}
    for name, (binding, spec) in specs.items():
        dtype, raw_shape = spec
        abi = binding["abi"]
        shape, active_shape, size_symbol = _native_view_bounds(raw_shape, abi, dim_bounds, label=label, name=name)
        lanes = dtype.lanes if isinstance(dtype, VectorType) else ()
        scalar = dtype.elem_type if lanes else dtype
        dtypes = scalar if isinstance(scalar, tuple) else (scalar,)
        strides = tuple(prod((*shape[axis + 1:], *lanes)) for axis in range(len(shape)))
        identity = tuple(f"local_coord_{axis}" for axis in range(len(shape)))
        offset = abi["pool_byte_offset"]
        required_alignment = max(alignment, abi["scalar_itemsize"])
        nbytes = prod(shape) * prod(lanes) * abi["scalar_itemsize"]
        view = abi.get("view_byte_offset")
        address_arguments = binding.get("address_arguments", ())
        linear_symbol, linear_stride = _native_view_linear_offset(
            abi, label=label, name=name, alignment=required_alignment, has_view=view is not None,
        )
        last_offset = offset + _native_view_layer_slice(
            abi, binding, label=label, name=name, alignment=alignment,
            layer_slices=layer_slices, nbytes=nbytes, size_symbol=size_symbol,
        )
        if linear_symbol is not None and size_symbol is not None and linear_symbol != size_symbol:
            raise CodegenError(f"{label} has mismatched affine offset and token symbols for {name!r}.")
        if (_static_shape(abi, "local_capacity_shape") != shape or _static_shape(abi, "logical_shape") != shape
                or tuple(map(str, abi["active_shape_expressions"])) != active_shape
                or tuple(abi["scalar_storage_strides"]) != strides
                or tuple(abi["storage_coordinate_expressions"]) != identity
                or tuple(abi["logical_coordinate_expressions"]) != identity
                or abi["scalar_dtype"] not in {value.value for value in dtypes}
                or tuple(abi["scalar_lane_shape"]) != lanes or abi["scalar_lane_count"] != prod(lanes)
                or abi["memory_sharing_scope"] != "chip" or abi["owner_count"] != 1
                or abi.get("placement_owner_count", 1) != 1 or abi["component_stride_scalar_elements"]
                or abi.get("pool_scope_stride_bytes", 0) or (view is None and address_arguments)
                or type(offset) is not int or offset < 0 or offset % required_alignment):
            raise CodegenError(f"{label} requires a complete contiguous CHIP view for {name!r}.")
        range_symbol = linear_symbol or size_symbol
        if size_symbol is not None:
            row_bytes = prod(shape[1:]) * prod(lanes) * abi["scalar_itemsize"]
            end_base = offset
            end_stride = linear_stride + row_bytes
        else:
            end_base = last_offset + nbytes
            end_stride = linear_stride
        ranges[name] = (binding["runtime_argument"], range_symbol, offset, linear_stride, end_base, end_stride)
        pointers[name] = _pointer(binding)
    if state_aliases:
        for source, destination in zip(_buffers(raw, "inputs", state_alias_input), _buffers(raw, "outputs", "result_1"),
                                       strict=True):
            if (_pointer(source) != _pointer(destination)
                    or source["abi"]["physical_buffer"] != destination["abi"]["physical_buffer"]):
                raise CodegenError(f"{label} requires state fields to retain their input aliases.")
    for name in pointers.keys() & set(writable):
        view_range = ranges[name]
        if any(other != name and _native_views_overlap(view_range, other_range, dim_bounds)
               and not ((name, other) in exact_aliases and view_range == other_range
                        and pointers[name] == pointers[other])
               for other, other_range in ranges.items()):
            raise CodegenError(f"{label} writable view {name!r} overlaps another live view.")
    return pointers
