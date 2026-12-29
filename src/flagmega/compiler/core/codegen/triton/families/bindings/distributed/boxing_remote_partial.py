# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Triton boxing remote partial."""

from __future__ import annotations

from collections.abc import Mapping
from math import prod

from flagmega.compiler.core.codegen.triton.families.bindings.common import _mesh_coordinates
from flagmega.compiler.core.codegen.triton.families.bindings.distributed.boxing_coordinates import (
    _REMOTE_PEER_VARIABLE,
    _cross_chip_remote_source,
    _device_rank_expression,
    _group_member_coordinates,
    _physical_component_owner,
    _placement_abi,
    _source_owner_coordinates,
)
from flagmega.compiler.core.codegen.triton.families.bindings.distributed.boxing_split import _split_hierarchy_axes
from flagmega.errors import CodegenError


def _partial_group_axis_split(
    hierarchy: tuple[int, ...], levels: str, axes: tuple[int, ...]
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Separate a reduction group into peer-chip axes and same-chip axes."""

    chip = tuple(
        axis
        for axis in axes
        if levels[axis] in {"c", "d"} and hierarchy[axis] > 1
    )
    return chip, tuple(axis for axis in axes if axis not in set(chip))


def _element_selected_chip_axes(
    source_abi: Mapping[str, object],
    crossing: tuple[int, ...],
    *,
    axes: tuple[int, ...],
) -> tuple[int, ...]:
    """Crossing chip axes the reduction group does not contain.

    A crossing chip axis inside the group makes every peer contribute to the
    same destination element, so the leaf still enumerates its destination by
    enumerating its own source region.  An axis outside the group instead picks
    one source chip per destination element, and then this chip's source region
    names only its own share of that destination: the leaf has to iterate the
    destination domain.  Which domain is iterated is decided before the leaf's
    offsets are built, so the two kinds are told apart here.
    """

    if not crossing:
        return ()
    hierarchy, levels = _placement_abi(source_abi)
    group = set(_partial_group_axis_split(hierarchy, levels, axes)[0])
    return tuple(axis for axis in crossing if axis not in group)


def _element_selected_partial_source(
    source_abi: Mapping[str, object],
    crossing: tuple[int, ...],
    *,
    axes: tuple[int, ...],
    routed: bool,
    logical_coordinates,
    peer_variable: str = _REMOTE_PEER_VARIABLE,
    window_byte_offset: str = "boxing_source_byte_offset",
) -> tuple[dict[str, object], tuple[int, ...], None]:
    """Remote descriptor of a partial leaf whose peers hold distinct elements.

    When no member of the reduction group lives on a peer chip, the crossing
    axes split the source instead: one destination element is a reduction over
    a single chip's components, and which chip that is follows from the
    element's logical coordinate.  The peer loop therefore visits each chip once
    and a per-element predicate keeps the elements it owns, while the group is
    reduced inside that peer's instance exactly as a chip-local leaf reduces its
    own.  The component index stays the caller's routed decomposition: only the
    pool the group is read from changes.
    """

    hierarchy, levels = _placement_abi(source_abi)
    split = _split_hierarchy_axes(source_abi["distributed_type"])
    unselected = tuple(axis for axis in crossing if axis not in split)
    if unselected:
        raise CodegenError(
            "A partial Boxing that reads peer chips must either reduce those "
            f"peers or split its source over them, but placement axes "
            f"{unselected} do neither."
        )
    if not routed:
        raise CodegenError(
            "A partial Boxing whose source chip varies per element must iterate "
            "its destination domain to reach every element of it."
        )
    _, owner_coordinates, _ = _source_owner_coordinates(
        source_abi, logical_coordinates
    )
    rank, extent = _device_rank_expression(hierarchy, levels, owner_coordinates)
    return (
        {
            # Each element selects its own source chip, so the peer loop visits
            # every chip and a mask keeps the elements this iteration owns.  A
            # peer holding none of them contributes the reduction's neutral,
            # which is the identity of the combine, so the sweep is exact.
            "remote_owner": rank,
            **_cross_chip_remote_source(
                source_abi, crossing,
                peer_expression=peer_variable, peer_count=extent,
                window_byte_offset=window_byte_offset,
            ),
        },
        # The whole group is reduced inside the selected peer's instance.
        axes,
        None,
    )


def _cross_chip_partial_source(
    source_abi: Mapping[str, object],
    crossing: tuple[int, ...],
    *,
    axes: tuple[int, ...],
    routed: bool,
    logical_coordinates,
    member_variable: str,
    peer_variable: str = _REMOTE_PEER_VARIABLE,
    window_byte_offset: str = "boxing_source_byte_offset",
) -> tuple[dict[str, object], tuple[int, ...], tuple[str, str] | None]:
    """Remote descriptor, same-chip group axes, and (base, member) owner offsets.

    A partial value's components are one per placement owner, but only the
    owners of one chip are materialized inside that chip's instance.  When the
    reduction group itself spans chips, the reduction runs as a scalar loop over
    the group's chip members - one peer instance per iteration - with the
    group's remaining (block) owners reduced inside each instance as before.
    When it does not, the crossing axes select one peer per destination element
    instead; a ``None`` offset pair asks the caller for its own owner
    decomposition. The base follows each output element; only the member
    varies along the reduction axis. They must not share one vector index:
    broadcasting a value-dependent owner onto the reduction axis creates
    a value-by-value cross product instead of one address per group member.
    """

    hierarchy, levels = _placement_abi(source_abi)
    chip_axes, local_axes = _partial_group_axis_split(hierarchy, levels, axes)
    if not chip_axes:
        return _element_selected_partial_source(
            source_abi, crossing, axes=axes, routed=routed,
            logical_coordinates=logical_coordinates,
            peer_variable=peer_variable, window_byte_offset=window_byte_offset,
        )
    outside = tuple(axis for axis in crossing if axis not in set(chip_axes))
    if outside:
        raise CodegenError(
            "A partial Boxing that reads peer chips must select its peers from "
            f"its reduction group, but placement axes {outside} "
            "cross chips outside it."
        )
    element_selected = tuple(
        axis
        for axis in sorted(_split_hierarchy_axes(source_abi["distributed_type"]))
        if levels[axis] == "c" and hierarchy[axis] > 1 and axis not in set(chip_axes)
    )
    if element_selected:
        # ``shard_id`` is a scalar, so one loop iteration reads one peer for
        # every element of the tile. A split chip axis outside the group would
        # need a different peer per element while reducing, which is a separate
        # lowering rather than a variation of this loop.
        raise CodegenError(
            "A partial Boxing cannot reduce peer chips while placement axes "
            f"{element_selected} select a source chip per element."
        )
    chip_coordinates = dict(
        zip(
            chip_axes,
            _group_member_coordinates(hierarchy, chip_axes, peer_variable),
            strict=True,
        )
    )
    if routed:
        # A routed destination selects the source owner per logical element, so
        # its split axes come from the inversion rather than from this chip.
        _, owner_coordinates, _ = _source_owner_coordinates(
            source_abi, logical_coordinates, group_coordinates=chip_coordinates,
        )
    else:
        # A matching map reduces this chip's own region: every axis outside the
        # group keeps the reader's own coordinate.
        owner_coordinates = list(_mesh_coordinates(len(hierarchy)))
        for axis, coordinate in chip_coordinates.items():
            owner_coordinates[axis] = coordinate
    # Only chip axes choose the instance, so the rank is complete before the
    # group's in-instance owners are substituted.
    rank, _ = _device_rank_expression(hierarchy, levels, owner_coordinates)
    if any(
        coordinate in rank
        for coordinate in _mesh_coordinates(len(hierarchy))
    ):
        # A chip axis outside the group keeps this reader's own coordinate, so
        # the rank is a runtime i64 mesh value and needs the i32 shard-id
        # narrowing. A rank built only from the unrolled peer ordinal stays a
        # Python integer, which selects the compile-time shard-id lowering.
        rank = f"({rank}).to(tl.int32)"
    member_coordinates = ["0"] * len(hierarchy)
    for axis, coordinate in zip(
        local_axes,
        _group_member_coordinates(hierarchy, local_axes, member_variable),
        strict=True,
    ):
        owner_coordinates[axis] = "0"
        member_coordinates[axis] = coordinate
    component_base = _physical_component_owner(source_abi, owner_coordinates, hierarchy)
    component_member = (
        _physical_component_owner(source_abi, member_coordinates, hierarchy)
        if local_axes else member_variable
    )
    return (
        _cross_chip_remote_source(
            source_abi, crossing,
            peer_expression=rank,
            peer_count=prod((hierarchy[axis] for axis in chip_axes), start=1),
            window_byte_offset=window_byte_offset,
        ),
        local_axes,
        (component_base, component_member),
    )
