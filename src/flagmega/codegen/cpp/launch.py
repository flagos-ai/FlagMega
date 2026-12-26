# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Resolve C++ launch geometry and barrier resources."""

from __future__ import annotations

from collections.abc import Mapping

from flagmega.abi.native.config import CppCodegenConfig
from flagmega.codegen.cpp.platforms.amd import AMD_BLOCK_THREADS
from flagmega.codegen.cpp.platforms.hexagon.launch import execution_plan, launch_flags
from flagmega.errors import CodegenError


def _cpp_block_threads(descriptor, capability, config: CppCodegenConfig) -> int:
    threads = config.block_threads
    if threads is None:
        threads = (1 if descriptor["platform"] == "hexagon"
                   else int(capability.warp_size) if descriptor["platform"] == "cpu"
                   else int(descriptor["num_warps"]) * int(capability.warp_size))
        # A prefill recurrence owns one state row per thread; every other AMD kernel assumes the full block.
        calls = descriptor.get("render_calls", ())
        exact = bool(calls) and all(
            call.get("family") == "gdn_recurrent" and call.get("variant") == "sequence" for call in calls
        )
        if descriptor["platform"] == "amd" and not exact:
            threads = max(threads, AMD_BLOCK_THREADS)
    if threads <= 0 or threads % capability.warp_size or threads > capability.max_threads_per_block:
        raise CodegenError(
            f"C++ block_threads={threads} must be a positive multiple of the target "
            f"warp size {capability.warp_size}, at most {capability.max_threads_per_block}.")
    return threads


def _cpp_launch_fields(descriptor, platform, worker_execution):
    hexagon = {}
    if platform == "hexagon":
        flags = launch_flags(descriptor.get("render_calls", ()))
        hexagon = {"hexagon_launch_flags": flags, "hexagon_execution_plan": execution_plan(flags)}
    return {
        "launch_admission": (
            "cuda-occupancy-cooperative/v1" if platform in ("nvidia", "amd")
            else "hexagon-sequential/v1" if platform == "hexagon"
            else "cpu-worker/v1" if worker_execution else "corex-sm-bound/v1"
        ),
        "launch_abi_version": 2 if platform in ("nvidia", "amd") else 1,
        **hexagon,
        "launch_scratch": ({
            "kind": "grid-barrier-counters/v1",
            "count": _grid_barrier_counter_slots(descriptor),
            "nbytes": 4 * _grid_barrier_counter_slots(descriptor),
            "dtype": "int32",
            "reset": "per-launch-stream",
        } if platform in ("nvidia", "amd") and descriptor.get("barrier_abi", descriptor.get("distributed_entry"))
           else None),
    }


def _grid_barrier_counter_slots(descriptor: Mapping[str, object]) -> int:
    """Size the generated package's grid-barrier counter array.

    Slot 0 is the whole-grid barrier. Each axis group then needs one slot per
    *instance* of that group -- the CTAs sharing a group's axes rendezvous
    independently of the CTAs at other coordinates on the axes it excludes, so
    they cannot share a counter. The instance count is the product of the mesh
    extents the group does not span.
    """

    return 1 + sum(
        instances for _, instances in _barrier_group_bases(descriptor).values()
    )


def _barrier_group_bases(
    descriptor: Mapping[str, object]
) -> dict[str, tuple[int, int]]:
    """Per-group ``(counter base, instance count)`` in the counter array.

    Groups are laid out after slot 0 in descriptor order, each occupying as
    many consecutive slots as it has instances. Without a per-group base, two
    groups' instance indices would collide and one group's arrivals would
    release the other.
    """

    hierarchy = tuple(int(value) for value in descriptor.get("mesh_hierarchy", ()))
    bases: dict[str, tuple[int, int]] = {}
    cursor = 1
    for group in descriptor.get("grid_barrier_axis_groups", ()):
        axes = {int(value) for value in group.get("axes", ())}
        instances = 1
        for axis, extent in enumerate(hierarchy):
            if axis not in axes:
                instances *= extent
        bases[str(group["key"])] = (cursor, instances)
        cursor += instances
    return bases


def _grid_total_blocks(descriptor: Mapping[str, object]) -> int:
    grid = descriptor.get("grid")
    if not isinstance(grid, (tuple, list)) or len(grid) != 3:
        raise CodegenError("C++ package descriptor has no three-dimensional grid.")
    total = 1
    for extent in grid:
        total *= int(extent)
    return total
