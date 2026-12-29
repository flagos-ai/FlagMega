# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Triton boxing coordinates."""

from __future__ import annotations

from collections.abc import Mapping
from math import prod

from flagmega.compiler.core.codegen.triton.families.bindings.common import (
    _mesh_coordinates,
    _static_shape,
    _triton_dtype,
)
from flagmega.compiler.core.codegen.triton.families.bindings.distributed.boxing_groups import _linear_owner_expression
from flagmega.compiler.core.codegen.triton.families.bindings.distributed.boxing_split_policy import _invert_split_axis
from flagmega.compiler.core.codegen.triton.layout.physical_access import emit_remote_storage_pointer
from flagmega.errors import CodegenError
from flagmega.ir import block_owner_axes, boxing_crossing_chip_axes, is_local_shard_subview, type_from_data


def _boxing_iteration_domain(
    crossing, result_space, result_abi, source_space, transition, source_abi, target_type, source
):
    if crossing:
        # A source-domain scatter only visits this chip's own elements. Each
        # private destination instance needs the complete destination region,
        # so peer reads must invert the source map from destination coordinates.
        mode = "canonical_copy" if result_space == "canonical_global" else "gather"
        iteration_abi = result_abi
        logical_abi = result_abi
    elif result_space == "canonical_global" and (
        source_space in {"local", "parent_shard_local"}
        or (transition == "tensor_store" and result_abi.get("memory_sharing_scope") == "chip")
    ):
        # Publication into shared canonical storage visits the source's
        # semantic shard. A private allocation may have canonical addresses
        # without holding current values outside that shard; iterating the
        # destination would publish stale values from other CTAs' regions.
        mode = "scatter"
        iteration_abi = source_abi
        logical_abi = source_abi
    elif source_space == "canonical_global" and result_space == "local":
        mode = "gather"
        iteration_abi = result_abi
        logical_abi = result_abi
    elif source_space == "canonical_global" and result_space == "canonical_global":
        mode = "canonical_copy"
        iteration_abi = result_abi
        logical_abi = result_abi
    elif _boxing_is_local_narrowing(source_abi, result_abi, target_type=target_type):
        mode = "local_gather"
        iteration_abi = result_abi
        logical_abi = result_abi
    elif (source_abi.get("storage_kind") in {"compact_per_owner", "compact_per_chip"}
          and source_abi.get("memory_sharing_scope") == "chip"
          and result_space == "local"):
        from flagmega.compiler.core.codegen.triton.layout.cooperative_access import require_chip_shared
        require_chip_shared(source, "value", owner="Boxing chip gather")
        mode = "chip_gather"
        iteration_abi = result_abi
        logical_abi = result_abi
    else:
        source_mapping = tuple(source_abi["logical_coordinate_expressions"])
        result_mapping = tuple(result_abi["logical_coordinate_expressions"])
        if (
            source_mapping != result_mapping
            or tuple(source_abi["local_capacity_shape"])
            != tuple(result_abi["local_capacity_shape"])
        ):
            raise CodegenError(
                "Compact-to-compact Boxing with different owner maps requires "
                "an explicit routed transfer lowering."
            )
        mode = "local_copy"
        iteration_abi = source_abi
        logical_abi = source_abi
    return mode, iteration_abi, logical_abi


def _boxing_is_local_narrowing(source_abi, result_abi, *, target_type=None):
    """Prove containment before inverting a compact source's owner map."""
    types = []
    for abi in (source_abi, result_abi):
        if abi.get("coordinate_space") not in {"local", "parent_shard_local"}:
            return False
        data = abi.get("distributed_type")
        if not isinstance(data, Mapping) or data.get("kind") != "distributed":
            return False
        types.append(type_from_data(data))
    return is_local_shard_subview(types[0], target_type or types[1])


_REMOTE_PEER_VARIABLE = "boxing_peer"


def _boxing_leaf_crossing_chip_axes(source_abi, result_abi, *, target_type=None) -> tuple[int, ...]:
    """Chip axes whose peer instances one leaf must read, from its ABIs.

    Every chip owns a private instance of a distributed buffer at identical
    pool offsets, so a leaf whose destination region is not contained in the
    same chip's source region has to address the peers explicitly.
    """

    source = source_abi.get("distributed_type")
    if not isinstance(source, Mapping) or source.get("kind") != "distributed":
        return ()
    source_type = type_from_data(source)
    result = result_abi.get("distributed_type")
    result_type = (
        type_from_data(result)
        if isinstance(result, Mapping) and result.get("kind") == "distributed"
        # Boxing preserves the logical tensor, so a plain destination is the
        # source's logical type: it is materialized whole on every chip.
        else source_type.tensor
    )
    return boxing_crossing_chip_axes(source_type, target_type or result_type)


def _placement_abi(abi: Mapping[str, object]) -> tuple[tuple[int, ...], str]:
    distributed = abi.get("distributed_type")
    placement = (
        None if not isinstance(distributed, Mapping) else distributed.get("placement")
    )
    if not isinstance(placement, Mapping):
        raise CodegenError("Cross-chip Boxing source has no placement ABI.")
    hierarchy = tuple(int(value) for value in placement.get("hierarchy", ()))
    levels = str(placement.get("hierarchy_levels", ""))
    if not hierarchy or len(levels) != len(hierarchy):
        raise CodegenError("Cross-chip Boxing placement ABI is incomplete.")
    return hierarchy, levels


def _group_member_coordinates(
    hierarchy: tuple[int, ...], axes: tuple[int, ...], member: str
) -> tuple[str, ...]:
    """Decompose a dense group ordinal into per-axis placement coordinates."""

    coordinates: dict[int, str] = {}
    remaining = f"({member})"
    for position, axis in enumerate(reversed(axes)):
        extent = hierarchy[axis]
        is_most_major = position == len(axes) - 1
        coordinates[axis] = (
            remaining if is_most_major else f"(({remaining}) % {extent})"
        )
        if not is_most_major:
            remaining = f"(({remaining}) // {extent})"
    return tuple(coordinates[axis] for axis in axes)


def _replicated_owner_coordinates(
    hierarchy: tuple[int, ...], levels: str
) -> list[str]:
    """Owner coordinates for axes that do not distinguish source components.

    A block axis' owners share one chip instance, so any of their components
    holds the replicated value.  A chip/node axis does not: owner ``0``'s
    component only exists inside chip ``0``'s instance, so a replicated chip
    axis must keep this chip's own coordinate.
    """

    mesh = _mesh_coordinates(len(hierarchy))
    return [
        mesh[axis] if levels[axis] in {"c", "d"} else "0"
        for axis in range(len(hierarchy))
    ]


def _source_owner_coordinates(
    abi,
    logical_coordinates,
    *,
    group_coordinates: Mapping[int, str] | None = None,
):
    """Invert a value's owner map into local and owner-coordinate expressions.

    ``group_coordinates`` pins the axes whose owner a reduction group selects
    explicitly: a partial axis' component is chosen by the group member, not by
    the logical coordinate, so the caller's expression replaces this chip's own
    coordinate on those axes.
    """

    distributed = abi["distributed_type"]
    hierarchy, levels = _placement_abi(abi)
    owner_coordinates = _replicated_owner_coordinates(hierarchy, levels)
    for axis, coordinate in (group_coordinates or {}).items():
        if axis < 0 or axis >= len(hierarchy):
            raise CodegenError("Owner group axis is outside its placement.")
        owner_coordinates[axis] = coordinate
    exclusive = distributed.get("exclusive")
    if isinstance(exclusive, Mapping):
        # An E value exists only on its selected owner, so a reader outside
        # that owner group addresses the owner's coordinates, not its own.
        axes = tuple(int(value) for value in exclusive.get("axes", ()))
        owners = exclusive.get("owner_coordinates")
        owners = (0,) * len(axes) if owners is None else tuple(int(value) for value in owners)
        if not axes or len(axes) != len(owners) or any(
            axis < 0 or axis >= len(hierarchy) for axis in axes
        ):
            raise CodegenError("Cross-chip Boxing source has invalid E owner axes.")
        for axis, owner in zip(axes, owners, strict=True):
            owner_coordinates[axis] = str(owner)
    coordinates = []
    for coordinate, extent, policy in zip(
        logical_coordinates, _static_shape(abi, "logical_shape"),
        distributed["axis_policies"], strict=True,
    ):
        local, owners = _invert_split_axis(coordinate, str(extent), policy, hierarchy)
        coordinates.append(local)
        for axis, owner in owners:
            owner_coordinates[axis] = owner
    return tuple(coordinates), owner_coordinates, hierarchy


def _device_rank_expression(
    hierarchy: tuple[int, ...], levels: str, owner_coordinates
) -> tuple[str, int]:
    """Linearize chip coordinates into one owner's FlagCX device rank.

    ``_mesh_context`` derives every ``c`` coordinate from that rank with these
    strides, so this expression inverts the generated ``shard_coord``
    definitions and keeps both sides of the ABI in agreement.
    """

    axes = [
        axis
        for axis, level in enumerate(levels)
        if level == "c" and hierarchy[axis] > 1
    ]
    terms = []
    for position, axis in enumerate(axes):
        stride = prod((hierarchy[other] for other in axes[position + 1:]), start=1)
        coordinate = owner_coordinates[axis]
        terms.append(
            f"({coordinate})" if stride == 1 else f"({coordinate}) * {stride}"
        )
    extent = prod((hierarchy[axis] for axis in axes), start=1)
    return (" + ".join(terms) if terms else "0"), extent


def _cross_chip_remote_source(
    source_abi: Mapping[str, object],
    crossing: tuple[int, ...],
    *,
    peer_expression: str,
    peer_count: int,
    window_byte_offset: str = "boxing_source_byte_offset",
) -> dict[str, object]:
    """Describe the peer-instance read one crossing leaf has to perform."""

    _, levels = _placement_abi(source_abi)
    node_axes = tuple(axis for axis in crossing if levels[axis] == "d")
    if node_axes:
        raise CodegenError(
            "A Boxing that reads a peer node's instance requires an inter-node "
            f"transfer; placement axes {node_axes} are node level."
        )
    if peer_count <= 1:
        raise CodegenError(
            "A cross-chip Boxing requires a chip axis with several owners."
        )
    return {
        "remote_source": emit_remote_storage_pointer(
            source_abi, peer=peer_expression,
            window_byte_offset=window_byte_offset,
        ),
        "remote_peers": peer_count,
        "remote_value_type": _triton_dtype(str(source_abi["scalar_dtype"])),
        # The peer instances are addressed inside one FlagCX symmetric window,
        # so the runtime has to register this pool as that window.
        "remote_window_pool": str(source_abi.get("memory_space")),
    }


def _physical_component_owner(abi, coordinates, hierarchy):
    """Project logical owners onto the components actually in this pool image."""
    if abi.get("storage_kind") == "compact_per_chip":
        storage = type_from_data(abi.get("distributed_backing_type") or abi["distributed_type"])
        axes = block_owner_axes(storage)
        return (_linear_owner_expression([coordinates[axis] for axis in axes],
                                         tuple(hierarchy[axis] for axis in axes)) if axes else "0")
    return _linear_owner_expression(coordinates, hierarchy)


def _compact_source_coordinates(abi, logical_coordinates):
    coordinates, owner_coordinates, hierarchy = _source_owner_coordinates(
        abi, logical_coordinates
    )
    return coordinates, _linear_owner_expression(owner_coordinates, hierarchy)
