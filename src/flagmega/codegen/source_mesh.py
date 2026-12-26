# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Project device mesh and shared template launch context."""

from __future__ import annotations

from collections.abc import Mapping
from math import prod

from flagmega.abi.programs.prefetch import PREFETCH_PROGRESS_SLOTS
from flagmega.errors import CodegenError


def _local_mesh(value: object = None) -> dict[str, object]:
    if value is None:
        return {
            "grid_mesh": None,
            "mesh_hierarchy": (),
            "mesh_axis_names": (),
            "mesh_levels": (),
            "mesh_axes": (),
            "mesh_rank": 0,
            "mesh_size": 1,
            "mesh_axis_sources": (),
            "mesh_coordinate_strides": (),
            "mesh_device_extent": 1,
            "mesh_node_extent": 1,
            "mesh_requires_device_dptr": False,
            "mesh_topology_repr": "{}",
            "mesh_axes_repr": "[]",
        }
    topology = _mesh_context(value)
    return {
        **topology,
        "grid_mesh": None,
        # An ordinary launch executes one logical owner.  Retain placement
        # coordinates for generated address/writer expressions but do not turn
        # their logical topology into a multi-CTA launch.
        "mesh_size": 1,
    }


def _mesh_context(value: object) -> dict[str, object]:
    if not isinstance(value, Mapping):
        raise CodegenError("Cooperative TIR codegen requires grid_mesh metadata.")
    hierarchy = tuple(int(item) for item in value.get("hierarchy", ()))
    names = str(value.get("name", ""))
    levels = str(value.get("hierarchy_levels", ""))
    if not hierarchy or len(names) != len(hierarchy) or len(levels) != len(hierarchy):
        raise CodegenError(
            "Triton distributed codegen requires a non-empty placement whose "
            "axis names and hierarchy levels match its rank."
        )
    if any(item <= 0 for item in hierarchy):
        raise CodegenError("Triton grid-mesh dimensions must be positive.")
    if any(level not in {"c", "d", "b"} for level in levels):
        raise CodegenError("Triton grid-mesh levels must be drawn from c/d/b.")
    if "b" not in levels:
        raise CodegenError("Triton distributed launch has no physical block axis.")
    # ``c``/``d`` coordinates identify a device/node rank through FlagCX;
    # only ``b`` coordinates are materialized by the per-rank Triton grid.
    # Keep placement rank/order for address arithmetic while exposing the
    # canonical TLE names for runtime shard queries.
    axis_names = tuple(
        "device" if level == "c" else "node" if level == "d" else f"block_{name}"
        for name, level in zip(names, levels, strict=True)
    )
    if len({name for name, level in zip(axis_names, levels, strict=True) if level == "b"}) != levels.count("b"):
        raise CodegenError("Triton physical grid-mesh axis names must be unique.")
    device_extent = prod(hierarchy[index] for index, level in enumerate(levels) if level == "c")
    node_extent = prod(hierarchy[index] for index, level in enumerate(levels) if level == "d")
    topology: dict[str, object] = {}
    if node_extent > 1:
        topology["node"] = node_extent
    if device_extent > 1:
        topology["device"] = device_extent
    topology["block"] = [(axis_names[index], hierarchy[index]) for index, level in enumerate(levels) if level == "b"]
    mesh_axis_sources = tuple(
        "device" if level == "c" and hierarchy[index] > 1 else "node" if level == "d" and hierarchy[index] > 1 else None
        for index, level in enumerate(levels)
    )
    mesh_coordinate_strides = tuple(
        prod(
            hierarchy[next_index]
            for next_index in range(index + 1, len(hierarchy))
            if mesh_axis_sources[next_index] == mesh_axis_sources[index]
        )
        if mesh_axis_sources[index] is not None
        else 1
        for index in range(len(hierarchy))
    )
    axes = tuple(
        {
            "placement_axis": index,
            "name": name,
            "size": hierarchy[index],
            "level": levels[index],
        }
        for index, name in enumerate(axis_names)
    )
    return {
        "grid_mesh": {
            "hierarchy": list(hierarchy),
            "name": names,
            "hierarchy_levels": levels,
        },
        "mesh_hierarchy": hierarchy,
        "mesh_axis_names": axis_names,
        "mesh_levels": tuple(levels),
        "mesh_axes": axes,
        "mesh_rank": len(hierarchy),
        "mesh_size": prod(hierarchy),
        "mesh_axis_sources": mesh_axis_sources,
        "mesh_coordinate_strides": mesh_coordinate_strides,
        "mesh_device_extent": device_extent,
        "mesh_node_extent": node_extent,
        "mesh_requires_device_dptr": device_extent > 1 or node_extent > 1,
        "mesh_topology_repr": repr(topology),
        "mesh_axes_repr": repr(
            [(axis_names[index], hierarchy[index]) for index, level in enumerate(levels) if level == "b"]
        ),
    }


def _shared_template_context(
    calls: list[dict[str, object]],
) -> dict[str, object]:
    matrix_calls = [call for call in calls if call["family"] in {"block_fp8", "matmul_glu"}]
    recurrent = next(
        (call for call in calls if call["family"] == "gdn_recurrent"),
        {},
    )
    elementwise = next(
        (call for call in calls if call["family"] == "elementwise"),
        {},
    )
    return {
        "shared_silu": any(call["family"] in {"gdn_convolution", "gdn_recurrent", "matmul_glu"} for call in calls),
        "tn": max(
            (int(call.get("tile_n", 128)) for call in matrix_calls),
            default=128,
        ),
        "recurrent_value_tile": int(recurrent.get("value_tile", 4)),
        "gdn_helper_variant": recurrent.get("variant", "persistent"),
        "head_block": int(recurrent.get("head_block", 128)),
        "projection_tile": int(recurrent.get("projection_tile", 128)),
        "query_scale_repr": str(recurrent.get("query_scale", "1.0")),
        "elementwise_block": int(elementwise.get("tile", 256)),
        "elementwise_packed_axes": False,
        "fastest_axis_order": (),
        "padded_shape": (),
        "logical_strides": (),
        "logical_shape": (),
        "prefetch_slots": PREFETCH_PROGRESS_SLOTS,
    }
