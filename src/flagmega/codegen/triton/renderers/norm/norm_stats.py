# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Triton norm stats."""

from __future__ import annotations

from collections.abc import Mapping
from math import prod

from flagmega.codegen.triton.layout.physical_access import emit_active_extent, emit_local_scalar_offset
from flagmega.codegen.triton.renderers.common import (
    _active_prefix_size,
    _bounded_vector_tile,
    _buffer,
    _logical_dimensions,
    _pointer,
    _static_shape,
    _tensor_type,
    _unflattened_coordinates,
)
from flagmega.codegen.triton.renderers.distributed.boxing import _canonical_writer_active
from flagmega.codegen.triton.renderers.norm.norm_q8 import _sm120_norm_q8_call
from flagmega.errors import CodegenError


def _canonical_norm_stats_execution_active(raw, call) -> str | None:
    """Elect computation only when the existing writer sees a complete replica.

    Logical B distribution alone does not prove physical sharing. Operation
    scratch, partial/private storage and internal synchronization keep their
    original participants; pooled input/result storage is not operation scratch.
    """
    if (raw.get("family") != "norm_stats" or raw.get("variant") != "local"
            or raw.get("semantic_op") != "nn.norm_stats"
            or raw.get("implementation") != "tir.norm_stats.local"
            or raw.get("execution_kind") != "local_shard"):
        return None
    facts = raw.get("facts", {})
    if (facts.get("internal_grid_barriers", 0) or raw.get("workspaces")
            or raw.get("shared_workspaces")
            or any(value for fields in (raw, facts) for name, value in fields.items()
                   if name.startswith("pipeline_") or name in {"effects", "side_effects", "side_effecting"})):
        return None
    if len(raw.get("inputs", ())) != 1 or len(raw.get("outputs", ())) != 1:
        return None
    parameters = (raw["inputs"][0], raw["outputs"][0])
    if any(len(parameter.get("buffers", ())) != 1 for parameter in parameters):
        return None
    abis = (_buffer(raw, "inputs", "input")["abi"],
            _buffer(raw, "outputs", "result")["abi"])
    if any(abi.get("storage_kind") != "canonical_global"
           or abi.get("coordinate_space") != "canonical_global"
           or abi.get("memory_sharing_scope") != "chip" for abi in abis):
        return None
    placements = []
    for index, abi in enumerate(abis):
        placement = _complete_norm_stats_placement(abi, index)
        if placement is None:
            return None
        placements.append(placement)
    if placements[0] != placements[1]:
        return None
    return call["writer_active"]


def _complete_norm_stats_placement(abi, index):
    distributed = abi.get("distributed_type")
    if distributed is None:
        return None
    if not isinstance(distributed, Mapping):
        raise CodegenError("Complete NormStats requires a valid distributed ABI.")
    placement = distributed.get("placement")
    if not isinstance(placement, Mapping):
        raise CodegenError("Complete NormStats has no placement ABI.")
    hierarchy = placement.get("hierarchy")
    if (not isinstance(hierarchy, (tuple, list)) or not hierarchy
            or any(type(extent) is not int or extent <= 0 for extent in hierarchy)):
        raise CodegenError("Complete NormStats placement extents must be positive integers.")
    levels = placement.get("hierarchy_levels", "") or "b" * len(hierarchy)
    if (not isinstance(levels, str) or len(levels) != len(hierarchy)
            or any(level not in "bcd" for level in levels)):
        raise CodegenError("Complete NormStats placement levels must match its rank.")
    policies = distributed.get("axis_policies")
    shape = _static_shape(abi, "local_capacity_shape")
    if (not isinstance(policies, (tuple, list)) or len(policies) != len(shape)
            or any(not isinstance(policy, Mapping)
                   or policy.get("kind") not in {"broadcast", "split"} for policy in policies)):
        raise CodegenError("Complete NormStats has invalid axis policies.")
    if distributed.get("partial") is not None or any(
            policy["kind"] != "broadcast" for policy in policies):
        return None
    if tuple(abi.get("logical_shape", ())) != shape:
        return None
    exclusive = distributed.get("exclusive")
    if exclusive is not None:
        if not isinstance(exclusive, Mapping):
            raise CodegenError("Complete NormStats has an invalid E domain.")
        axes = exclusive.get("axes", ())
        owners = exclusive.get("owner_coordinates")
        owners = (0,) * len(axes) if owners is None else owners
        if (not isinstance(axes, (tuple, list)) or not isinstance(owners, (tuple, list))
                or not axes or len(axes) != len(owners)
                or any(type(axis) is not int or not 0 <= axis < len(hierarchy) for axis in axes)
                or len(set(axes)) != len(axes)
                or any(type(owner) is not int or not 0 <= owner < hierarchy[axis]
                       for axis, owner in zip(axes, owners, strict=True))):
            raise CodegenError("Complete NormStats has invalid E owner coordinates.")
        # The unchanged canonical writer elects block coordinate zero for
        # complete B storage. An output domain excluding it proves no owner.
        if index == 1 and any(levels[axis] == "b" and owner != 0
                              for axis, owner in zip(axes, owners, strict=True)):
            return None
    return placement


def _norm_stats_call(raw) -> dict[str, object]:
    if raw.get("variant") == "sm120_fast":
        return _sm120_norm_q8_call(raw)
    reduction_layout = raw["parameters"].get("reduction_layout", "default")
    if not isinstance(reduction_layout, str) or reduction_layout not in {"default", "contiguous_8"}:
        raise CodegenError("TIR NormStats reduction_layout must be default or contiguous_8.")
    reduction_algorithm = raw["parameters"].get("reduction_algorithm", "tree")
    if not isinstance(reduction_algorithm, str) or reduction_algorithm not in {"tree", "fma_1024"}:
        raise CodegenError("TIR NormStats reduction_algorithm must be tree or fma_1024.")
    if reduction_algorithm != "tree" and reduction_layout != "default":
        raise CodegenError("TIR NormStats contiguous_8 requires the tree reduction algorithm.")
    source = _buffer(raw, "inputs", "input")
    result = _buffer(raw, "outputs", "result")
    source_abi = source["abi"]
    result_abi = result["abi"]
    source_shape = _static_shape(source_abi, "local_capacity_shape")
    result_shape = _static_shape(result_abi, "local_capacity_shape")
    attrs = raw.get("semantic_attrs", {})
    axis = int(attrs.get("axis", 0))
    axis = axis + len(source_shape) if axis < 0 else axis
    if axis < 0 or axis >= len(source_shape):
        raise CodegenError(
            f"TIR NormStats axis {attrs.get('axis')!r} is outside rank "
            f"{len(source_shape)}."
        )
    if any(not extent.is_fixed for extent in _logical_dimensions(source_abi)[axis:]):
        raise CodegenError("NormStats requires fixed reduction axes.")
    use_mean = bool(attrs.get("use_mean", False))
    if reduction_algorithm == "fma_1024" and use_mean:
        raise CodegenError("TIR NormStats fma_1024 supports RMS statistics only.")
    if reduction_algorithm == "fma_1024":
        distributed = source_abi.get("distributed_type") or {}
        if any(policy["kind"] != "broadcast" for policy in distributed.get("axis_policies", ())[axis:]):
            raise CodegenError("TIR NormStats fma_1024 requires complete reduction axes.")
    stats_count = 2 if use_mean else 1
    expected_result_shape = (
        stats_count, *source_shape[:axis],
        *(1 for _ in source_shape[axis:]),
    )
    if result_shape != expected_result_shape:
        raise CodegenError(
            "TIR NormStats result local shape does not preserve the input "
            f"prefix: expected {expected_result_shape}, got {result_shape}."
        )
    lane_count = int(source_abi.get("scalar_lane_count", 1))
    if lane_count <= 0:
        raise CodegenError("TIR NormStats requires a positive scalar lane count.")
    if int(result_abi.get("scalar_lane_count", 1)) != 1:
        raise CodegenError("TIR NormStats result must have a scalar element type.")

    outer_shape = source_shape[:axis]
    reduction_shape = source_shape[axis:]
    outer_coordinates = _unflattened_coordinates(
        outer_shape, "norm_outer_index"
    )
    physical_reduction = (
        "norm_reduction_offsets"
        if lane_count == 1
        else f"((norm_reduction_offsets) // {lane_count})"
    )
    reduction_coordinates = _unflattened_coordinates(
        reduction_shape, physical_reduction
    )
    source_coordinates = (*outer_coordinates, *reduction_coordinates)
    source_active = " & ".join(
        f"(({coordinate}) < ({emit_active_extent(source_abi, index)}))"
        for index, coordinate in enumerate(source_coordinates)
    ) or "True"
    outer_active = " & ".join(
        f"(({coordinate}) < ({emit_active_extent(source_abi, index)}))"
        for index, coordinate in enumerate(outer_coordinates)
    ) or "True"
    lane_coordinate = (
        None
        if lane_count == 1
        else f"((norm_reduction_offsets) % {lane_count})"
    )
    suffix_zeros = ("0",) * (len(source_shape) - axis)
    result_offsets = tuple(
        emit_local_scalar_offset(
            result_abi,
            (str(component), *outer_coordinates, *suffix_zeros),
        )
        for component in range(stats_count)
    )
    reduction_capacity = prod(reduction_shape, start=1) * lane_count
    group = int(attrs.get("reduction_group_size", 1))
    ordered_tree = group > 1 or attrs.get("reduction_order", "unspecified") != "unspecified"
    if ordered_tree and (reduction_layout != "default" or reduction_algorithm != "tree"):
        raise CodegenError("Grouped NormStats requires its declared tree, without an alternative reduction algorithm.")
    corex_fields = (
        _validate_corex_norm_stats_tiles(
            raw, source_abi, result_abi, axis, reduction_algorithm, reduction_layout,
        )
        if (
            raw["parameters"].get("corex_norm_stats_tiles") is True
            or (raw.get("variant") == "local" and "task_mapping" in raw["parameters"])
        )
        else {}
    )
    return {
        **corex_fields,
        "reduction_group_size": group,
        "ordered_tree": ordered_tree,
        "tiled_fma": attrs.get("reduction_order") == "tile_fma",
        "group_fma": attrs.get("reduction_order") == "group_fma",
        "reduction_group_seed_index": attrs.get("reduction_group_seed_index", 0),
        "reduction_block_traversal": attrs.get("reduction_block_traversal", "forward"),
        "reduction_tree_group_size": attrs.get("reduction_tree_group_size"),
        "reduction_block_size": attrs.get("reduction_block_size", reduction_capacity),
        "group_tile": 1 << (max(attrs.get("reduction_block_size", reduction_capacity) // group, 1) - 1).bit_length(),
        "norm_stats_reduction_layout": reduction_layout,
        "norm_stats_reduction_algorithm": reduction_algorithm,
        "source": _pointer(source),
        "result": _pointer(result),
        "partial_stats": None,
        "axis": axis,
        "use_mean": use_mean,
        "lane_count": lane_count,
        "outer_capacity": prod(outer_shape, start=1),
        **({"active_outer": _active_prefix_size(source_abi, axis)} if source_abi.get("active_shape_data") else {}),
        "reduction_capacity": reduction_capacity,
        "source_active": source_active,
        "outer_active": outer_active,
        "writer_active": _canonical_writer_active(result_abi),
        "source_offset": emit_local_scalar_offset(
            source_abi,
            source_coordinates,
            lane_coordinate=lane_coordinate,
        ),
        "result_offsets": result_offsets,
        "tile": _bounded_vector_tile(
            raw["parameters"]["block_size"],
            reduction_capacity,
            name="NormStats block_size",
        ),
    }


def _validate_corex_norm_stats_tiles(
    raw, source_abi, result_abi, axis, reduction_algorithm, reduction_layout,
) -> dict[str, object]:
    from flagmega.codegen.triton.layout.single_owner import corex_norm_stats_recipe
    from flagmega.errors import IRSchemaError
    from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe

    task_mapping = raw["parameters"].get("task_mapping")
    source_physical = source_abi.get("physical_buffer")
    result_physical = result_abi.get("physical_buffer")
    if (
        raw.get("platform") != "iluvatar"
        or raw.get("family") != "norm_stats"
        or raw.get("variant") != "local"
        or raw["parameters"].get("corex_norm_stats_tiles") is not True
        or reduction_algorithm != "tree"
        or reduction_layout != "default"
        or source_abi.get("owner_count") != 1
        or result_abi.get("owner_count") != 1
        or int(source_abi.get("pool_scope_stride_bytes", 0)) != 0
        or int(result_abi.get("pool_scope_stride_bytes", 0)) != 0
        or not isinstance(source_physical, str)
        or not source_physical
        or not isinstance(result_physical, str)
        or not result_physical
        or source_physical == result_physical
        or not isinstance(task_mapping, Mapping)
        or "work_size" not in task_mapping
    ):
        raise CodegenError("CoreX norm_stats tiles require a complete ordinary task mapping.")
    try:
        recipe = TaskLaunchRecipe.from_data(task_mapping)
    except IRSchemaError as error:
        raise CodegenError("CoreX norm_stats tiles require a complete ordinary task mapping.") from error
    expected = corex_norm_stats_recipe(_tensor_type(source_abi), _tensor_type(result_abi), axis)
    if (
        recipe.program_kind.value != "ordinary"
        or recipe.tile_size != 1
        or expected is None
        or expected != recipe
    ):
        raise CodegenError("CoreX norm_stats tiles require a complete ordinary task mapping.")
    return {
        "corex_norm_stats_tiles": True,
        "requires_task_launch": True,
        "task_launch_recipe": recipe.to_data(),
    }
