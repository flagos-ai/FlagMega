# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Triton norm apply."""

from __future__ import annotations

from collections.abc import Mapping
from math import prod

from flagmega.codegen.triton.layout.physical_access import (
    emit_active_extent,
    emit_local_scalar_offset,
    emit_logical_coordinate,
)
from flagmega.codegen.triton.renderers.common import (
    _access_in_result_domain,
    _active_prefix_size,
    _bounded_vector_tile,
    _buffer,
    _logical_dimensions,
    _norm_apply_stats_offsets,
    _pointer,
    _static_shape,
    _tensor_type,
    _triton_dtype,
    _unflattened_coordinates,
)
from flagmega.codegen.triton.renderers.distributed.boxing import _canonical_writer_active
from flagmega.codegen.triton.renderers.norm.norm_parameters import _norm_apply_parameter_offset
from flagmega.codegen.triton.renderers.norm.norm_q8 import _sm120_norm_q8_call
from flagmega.errors import CodegenError


def _norm_apply_call(raw) -> dict[str, object]:
    if raw.get("variant") == "sm120_fast":
        return _sm120_norm_q8_call(raw)
    return _norm_apply_context(raw, stats_formal="stats")


def _gated_norm_apply_call(raw) -> dict[str, object]:
    """Reuse the norm_apply access plan and add the gate in the result domain."""
    algorithm = raw["parameters"].get("inverse_std_algorithm", "rsqrt")
    if not isinstance(algorithm, str) or algorithm not in {"rsqrt", "sqrt_div"}:
        raise CodegenError(
            "TIR GatedNormApply inverse_std_algorithm must be rsqrt or sqrt_div; "
            f"got {algorithm!r}."
        )
    return {
        **_norm_apply_context(raw, stats_formal="stats", gate_formal="gate"),
        "inverse_std_algorithm": algorithm,
    }


def _norm_apply_context(
    raw, *, stats_formal: str, gate_formal: str | None = None
) -> dict[str, object]:
    source = _buffer(raw, "inputs", "input")
    stats = _buffer(raw, "inputs", stats_formal)
    scale = _buffer(raw, "inputs", "scale")
    bias = _buffer(raw, "inputs", "bias")
    result = _buffer(raw, "outputs", "result")
    source_abi = source["abi"]
    stats_abi = stats["abi"]
    scale_abi = scale["abi"]
    bias_abi = bias["abi"]
    result_abi = result["abi"]
    logical_shape = _logical_dimensions(result_abi)
    attrs = raw.get("semantic_attrs", {})
    axis = int(attrs.get("axis", 0))
    axis = axis + len(logical_shape) if axis < 0 else axis
    if axis < 0 or axis >= len(logical_shape):
        raise CodegenError(
            f"TIR NormApply axis {attrs.get('axis')!r} is outside rank "
            f"{len(logical_shape)}."
        )
    if any(not extent.is_fixed for extent in logical_shape[axis:]):
        raise CodegenError("NormApply requires fixed reduction axes.")
    use_mean = bool(attrs.get("use_mean", False))
    lane_count = int(result_abi.get("scalar_lane_count", 1))
    lane_shape = tuple(result_abi.get("scalar_lane_shape", ()))
    for name, abi in (
        ("input", source_abi), ("scale", scale_abi), ("bias", bias_abi),
    ):
        if (
            int(abi.get("scalar_lane_count", 1)) != lane_count
            or tuple(abi.get("scalar_lane_shape", ())) != lane_shape
        ):
            raise CodegenError(
                "TIR NormApply input/scale/bias/result vector lanes must "
                f"match; {name} differs from the result."
            )
    if int(stats_abi.get("scalar_lane_count", 1)) != 1:
        raise CodegenError("TIR NormApply statistics must use scalar elements.")

    local_shape = _static_shape(result_abi, "local_capacity_shape")
    scalar_capacity = prod(local_shape, start=1) * lane_count
    flat = "norm_apply_local_offsets"
    physical_flat = flat if lane_count == 1 else f"(({flat}) // {lane_count})"
    lane_coordinate = None if lane_count == 1 else f"(({flat}) % {lane_count})"
    local_coordinates = _unflattened_coordinates(local_shape, physical_flat)
    logical_coordinates = tuple(
        emit_logical_coordinate(result_abi, index, local_coordinates)
        for index in range(len(local_shape))
    )
    active = " & ".join(
        f"(({coordinate}) < ({emit_active_extent(result_abi, index)}))"
        for index, coordinate in enumerate(local_coordinates)
    ) or "True"
    domain = {
        "local_coordinates": local_coordinates,
        "logical_coordinates": logical_coordinates,
    }
    stats_offsets = _norm_apply_stats_offsets(
        stats_abi,
        result_abi,
        axis,
        local_coordinates,
        logical_coordinates,
        use_mean,
    )
    gate_context: dict[str, object] = {}
    if gate_formal is not None:
        gate = _buffer(raw, "inputs", gate_formal)
        gate_abi = gate["abi"]
        if (
            int(gate_abi.get("scalar_lane_count", 1)) != lane_count
            or tuple(gate_abi.get("scalar_lane_shape", ())) != lane_shape
        ):
            raise CodegenError(
                "TIR GatedNormApply gate vector lanes must match the result."
            )
        if _logical_dimensions(gate_abi) != logical_shape:
            raise CodegenError(
                "TIR GatedNormApply gate shape must equal the result shape."
            )
        activation = str(attrs.get("activation", "sigmoid"))
        if activation not in ("sigmoid", "silu", "swish"):
            raise CodegenError(
                f"TIR GatedNormApply activation {activation!r} is not supported."
            )
        gate_context = {
            "gate": _pointer(gate),
            "gate_offset": _access_in_result_domain(
                gate_abi, result_abi, domain, lane_coordinate=lane_coordinate,
            ),
            "gate_type": _triton_dtype(str(gate_abi["scalar_dtype"])),
            "activation": activation,
        }
    source_offset = _access_in_result_domain(
        source_abi, result_abi, domain,
        lane_coordinate=lane_coordinate,
    )
    result_offset = emit_local_scalar_offset(
        result_abi,
        local_coordinates,
        lane_coordinate=lane_coordinate,
    )
    tile = _bounded_vector_tile(
        raw["parameters"]["block_size"],
        scalar_capacity,
        name="NormApply block_size",
    )
    corex_fields = (
        _validate_corex_norm_apply_tiles(
            raw, gate_formal, source, stats, scale, bias, result, source_offset, result_offset, tile,
        )
        if (
            raw["parameters"].get("corex_norm_apply_tiles") is True
            or (gate_formal is None and raw.get("variant") == "local" and "task_mapping" in raw["parameters"])
        )
        else {}
    )
    return {
        **gate_context,
        **corex_fields,
        "source": _pointer(source),
        "stats": _pointer(stats),
        "scale": _pointer(scale),
        "bias": _pointer(bias),
        "result": _pointer(result),
        "axis": axis,
        "use_mean": use_mean,
        "lane_coordinate": lane_coordinate,
        "round_before_scale": bool(attrs.get("round_before_scale", False)),
        "local_capacity": scalar_capacity,
        "accurate_math": attrs.get("math_mode", "fast") == "accurate",
        "active": active,
        "writer_active": _canonical_writer_active(result_abi),
        "source_offset": source_offset,
        "stats_sum_offset": stats_offsets[0] if use_mean else None,
        "stats_square_sum_offset": stats_offsets[-1],
        "scale_offset": _norm_apply_parameter_offset(
            scale_abi,
            result_abi,
            axis,
            local_coordinates,
            logical_coordinates,
            lane_coordinate,
            "scale",
        ),
        "bias_broadcast_scalar": lane_count == 1 and all(
            extent == 1 for extent in _static_shape(bias_abi, "local_capacity_shape")),
        "bias_offset": _norm_apply_parameter_offset(
            bias_abi,
            result_abi,
            axis,
            local_coordinates,
            logical_coordinates,
            lane_coordinate,
            "bias",
        ),
        "result_offset": result_offset,
        "normalization_size": prod(extent.fixed_value for extent in logical_shape[axis:]) * lane_count,
        **({"active_elements": _active_prefix_size(result_abi, None, scale=lane_count)}
           if result_abi.get("active_shape_data") else {}),
        "tile": tile,
        "epsilon": repr(float(attrs.get("epsilon", 0.0))),
        "input_type": _triton_dtype(str(attrs.get("input_dtype", source_abi["scalar_dtype"]))),
        "input_conversion_type": (_triton_dtype(str(attrs["input_dtype"])) if attrs.get("input_dtype") else None),
        "output_type": _triton_dtype(str(result_abi["scalar_dtype"])),
    }


def _validate_corex_norm_apply_tiles(
    raw, gate_formal, source, stats, scale, bias, result, source_offset, result_offset, tile,
) -> dict[str, object]:
    from flagmega.codegen.triton.layout.single_owner import corex_norm_apply_recipe
    from flagmega.errors import IRSchemaError
    from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe

    source_abi = source["abi"]
    stats_abi = stats["abi"]
    scale_abi = scale["abi"]
    bias_abi = bias["abi"]
    result_abi = result["abi"]
    abis = (source_abi, stats_abi, scale_abi, bias_abi, result_abi)
    task_mapping = raw["parameters"].get("task_mapping")
    result_physical = result_abi.get("physical_buffer")
    if (
        raw.get("platform") != "iluvatar"
        or gate_formal is not None
        or raw.get("family") != "norm_apply"
        or raw.get("variant") != "local"
        or raw["parameters"].get("corex_norm_apply_tiles") is not True
        or any(abi.get("owner_count") != 1 for abi in abis)
        or any(int(abi.get("pool_scope_stride_bytes", 0)) != 0 for abi in abis)
        or not isinstance(result_physical, str)
        or not result_physical
        or any(not isinstance(abi.get("physical_buffer"), str) or not abi.get("physical_buffer") for abi in abis)
        or result_physical in {
            stats_abi["physical_buffer"],
            scale_abi["physical_buffer"],
            bias_abi["physical_buffer"],
        }
        or (
            source_abi["physical_buffer"] == result_physical
            and (source_offset != result_offset or _pointer(source) != _pointer(result))
        )
        or not isinstance(task_mapping, Mapping)
        or "work_size" not in task_mapping
    ):
        raise CodegenError("CoreX norm_apply tiles require a complete ordinary task mapping.")
    try:
        recipe = TaskLaunchRecipe.from_data(task_mapping)
    except IRSchemaError as error:
        raise CodegenError("CoreX norm_apply tiles require a complete ordinary task mapping.") from error
    expected = corex_norm_apply_recipe(
        _tensor_type(source_abi),
        _tensor_type(stats_abi),
        _tensor_type(scale_abi),
        _tensor_type(bias_abi),
        _tensor_type(result_abi),
        tile,
    )
    if (
        recipe.program_kind.value != "ordinary"
        or recipe.tile_size != tile
        or expected is None
        or expected != recipe
    ):
        raise CodegenError("CoreX norm_apply tiles require a complete ordinary task mapping.")
    return {
        "corex_norm_apply_tiles": True,
        "requires_task_launch": True,
        "task_launch_recipe": recipe.to_data(),
    }
