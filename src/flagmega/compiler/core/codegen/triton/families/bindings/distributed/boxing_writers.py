# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Triton boxing writers."""

from __future__ import annotations

from collections.abc import Mapping

from flagmega.compiler.core.codegen.triton.families.bindings.distributed.boxing_placement import _mesh_coordinate
from flagmega.compiler.core.codegen.triton.families.bindings.distributed.boxing_unique_writer import (
    _distributed_unique_writer_active,
)
from flagmega.errors import CodegenError


def _exclusive_participation_active(raw: Mapping[str, object]) -> str:
    """Return the owners required by a call's physical memory accesses.

    A canonical input in chip-wide memory can be read by every local block,
    including when only one block writes that value. Private inputs and
    exclusive outputs still restrict ordinary calls. A call containing an internal
    grid rendezvous instead needs every block of each participating chip;
    its buffer domains and writer masks still enforce exclusive data access.
    Chip/node exclusivity remains valid because a grid barrier is chip-local.
    """

    exclusive = None
    placement = None
    for section in ("inputs", "outputs", "workspaces"):
        for parameter in raw.get(section, ()):
            for binding in parameter.get("buffers", ()):
                abi = binding.get("abi", {})
                distributed = abi.get("distributed_type")
                if not isinstance(distributed, Mapping):
                    continue
                candidate = distributed.get("exclusive")
                if isinstance(candidate, Mapping):
                    candidate_placement = distributed.get("placement")
                    if section == "inputs" and abi.get("storage_kind") == "canonical_global":
                        if not isinstance(candidate_placement, Mapping):
                            raise CodegenError("E call has no placement ABI.")
                        hierarchy = tuple(candidate_placement.get("hierarchy", ()))
                        levels = str(candidate_placement.get("hierarchy_levels", "")) or "b" * len(hierarchy)
                        axes = tuple(int(axis) for axis in candidate.get("axes", ()))
                        owners = candidate.get("owner_coordinates")
                        owners = (0,) * len(axes) if owners is None else tuple(owners)
                        if len(levels) != len(hierarchy) or len(axes) != len(owners) or any(
                            axis < 0 or axis >= len(hierarchy) for axis in axes
                        ):
                            raise CodegenError("E call has invalid owner axes or placement levels.")
                        selected = tuple((axis, owner) for axis, owner in zip(axes, owners, strict=True)
                                         if levels[axis] != "b")
                        if not selected:
                            continue
                        candidate = {**candidate, "axes": tuple(axis for axis, _ in selected),
                                     "owner_coordinates": tuple(owner for _, owner in selected)}
                    if exclusive is None:
                        exclusive = candidate
                        placement = candidate_placement
                    elif exclusive != candidate:
                        raise CodegenError("One kernel call cannot mix different E owner predicates.")
    if exclusive is None:
        return "True"
    if not isinstance(placement, Mapping):
        raise CodegenError("E call has no placement ABI.")
    hierarchy = tuple(int(value) for value in placement.get("hierarchy", ()))
    axes = tuple(int(value) for value in exclusive.get("axes", ()))
    owners = exclusive.get("owner_coordinates")
    if owners is None:
        owners = (0,) * len(axes)
    owners = tuple(int(value) for value in owners)
    if not axes or len(axes) != len(owners) or any(axis < 0 or axis >= len(hierarchy) for axis in axes):
        raise CodegenError("E call has invalid owner axes.")
    selected = tuple(zip(axes, owners, strict=True))
    if raw.get("facts", {}).get("internal_grid_barriers", 0):
        levels = str(placement.get("hierarchy_levels", "")) or "b" * len(hierarchy)
        if len(levels) != len(hierarchy):
            raise CodegenError("E call has inconsistent placement levels.")
        selected = tuple((axis, owner) for axis, owner in selected if levels[axis] in {"c", "d"})
    return " & ".join(
        f"({_mesh_coordinate(axis, len(hierarchy))} == {owner})"
        for axis, owner in selected
    ) or "True"


def _tensor_output_writer_active(abi: Mapping[str, object]) -> str:
    """Publish a pure tensor output once per physical allocation/shard.

    Reference updates instead use their semantic head/page/slot domains; a
    canonical reference address alone does not describe the subset updated.
    """
    if (abi.get("memory_sharing_scope") != "block" and abi.get("distributed_type") is None
            and abi.get("coordinate_space") == "canonical_global"):
        # An unsplit plain tensor still has one shared physical allocation
        # when called from a cooperative entry. Local entries bind zero.
        return "(block_index == 0)"
    return _canonical_writer_active(abi)


def _canonical_writer_active(abi: Mapping[str, object], *, iteration_abi=None) -> str:
    # Canonical is an addressing convention. A block-private allocation must
    # be populated by every CTA, including replicas of a logical owner.
    # Keep domain-based writer election for a genuinely shared destination.
    if abi.get("memory_sharing_scope") == "block":
        return "True"
    if str(abi.get("storage_kind")) not in {"canonical_global", "compact_per_chip"}:
        return "True"
    return _chip_local_unique_writer_active(abi if iteration_abi is None else iteration_abi)


def _reduced_destination_writer_active(source_abi: Mapping[str, object]) -> str:
    """Elect writers for a destination this leaf has already reduced.

    Unlike :func:`_chip_local_unique_writer_active`, which must keep a partial
    chip axis as a writer because a partial is not a replica, this leaf stores
    the reduced value: the chip axes it did not split now hold identical copies
    and each of them owns a private instance of the destination pool, so every
    one of them has to publish into its own instance.
    """

    distributed = source_abi.get("distributed_type")
    if not isinstance(distributed, Mapping):
        return "True"
    placement = distributed.get("placement", {})
    levels = str(placement.get("hierarchy_levels", ""))
    split = {
        int(axis)
        for policy in distributed.get("axis_policies", ())
        if policy.get("kind") == "split"
        for stage in policy.get("stages", ())
        for axis in stage.get("hierarchy_axes", ())
    }
    # Unlike a materialized source, a reduced value carries no partial, so its
    # chip axes are replicas of the stored value no matter whether the
    # reduction or a broadcast made them so.
    replicas = tuple(
        axis
        for axis, level in enumerate(levels)
        if level in {"c", "d"} and axis not in split
    )
    return _distributed_unique_writer_active(
        source_abi, allow_redundant_axes=replicas
    )


def _chip_local_unique_writer_active(abi: Mapping[str, object]) -> str:
    """Elect writers per allocation, preserving distinct logical shards."""
    distributed = abi.get("distributed_type")
    if not isinstance(distributed, Mapping):
        return "True"
    placement = distributed.get("placement", {})
    levels = str(placement.get("hierarchy_levels", ""))
    used = {
        int(axis)
        for policy in distributed.get("axis_policies", ())
        if policy.get("kind") == "split"
        for stage in policy.get("stages", ())
        for axis in stage.get("hierarchy_axes", ())
    }
    # Chip-local allocations do not alias between device ranks. Every rank
    # must populate its own image, including its distinct Sum-partial value.
    # Peer reduction happens later; writer election must not discard peers'
    # contributions before they reach that collective.
    replicas = tuple(axis for axis, level in enumerate(levels) if level in {"c", "d"} and axis not in used)
    return _distributed_unique_writer_active(abi, allow_redundant_axes=replicas)
