# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Bind launch resources and tensor descriptor tables."""

from __future__ import annotations

import re
from collections.abc import Mapping

from flagmega.abi.memory.descriptor_resources import DescriptorResources
from flagmega.errors import CodegenError


def _host_tensor_descriptor_specs(
    package_plan: Mapping[str, object],
    root_signature: list[str],
) -> tuple[Mapping[str, object], ...]:
    raw = package_plan.get("host_tensor_descriptor_specs", ())
    if not isinstance(raw, (tuple, list)):
        raise CodegenError("TIR package host_tensor_descriptor_specs must be a sequence.")
    specs = tuple(raw)
    if any(not isinstance(value, Mapping) for value in specs):
        raise CodegenError("TIR package host tensor descriptor specs must be mappings.")
    names = tuple(str(value.get("name", "")) for value in specs)
    sources = tuple(str(value.get("source", "")) for value in specs)
    if (
        any(not value for value in (*names, *sources))
        or len(set(names)) != len(names)
        or set(names).intersection(root_signature)
    ):
        raise CodegenError(
            "TIR package host tensor descriptors require unique non-empty ABI names disjoint from pointer arguments."
        )
    unknown_sources = sorted(set(sources) - set(root_signature))
    if unknown_sources:
        raise CodegenError(f"TIR package host tensor descriptors reference unknown roots: {unknown_sources}.")
    return specs


def _merge_host_tensor_descriptor_specs(
    explicit: tuple[Mapping[str, object], ...],
    generated: tuple[Mapping[str, object], ...],
    root_signature: list[str],
) -> tuple[Mapping[str, object], ...]:
    specs = (*explicit, *generated)
    names = tuple(str(value.get("name", "")) for value in specs)
    sources = tuple(str(value.get("source", "")) for value in specs)
    if any(not value for value in (*names, *sources)):
        raise CodegenError("TIR package host tensor descriptors require non-empty names and sources.")
    if len(set(names)) != len(names):
        duplicates = sorted({name for name in names if names.count(name) > 1})
        raise CodegenError(f"TIR package host tensor descriptor names are duplicated: {duplicates}.")
    conflicts = sorted(set(names).intersection(root_signature))
    if conflicts:
        raise CodegenError(f"TIR package host tensor descriptor names conflict with pointer arguments: {conflicts}.")
    unknown_sources = sorted(set(sources) - set(root_signature))
    if unknown_sources:
        raise CodegenError(f"TIR package host tensor descriptors reference unknown roots: {unknown_sources}.")
    return tuple(specs)


def _device_window_storage(
    wrappers: list[dict[str, object]],
    root_binding: Mapping[str, object],
) -> str | None:
    """Return the pool a kernel reads through peer chips, if any.

    Remote reads address the peer's instance at this pool's own offsets, so the
    registered FlagCX symmetric window has to be the pool allocation itself.
    One window exists per process, so two pools read remotely cannot both be
    registered.
    """

    storages = {
        str(leaf["remote_window_pool"])
        for call in wrappers
        for leaf in (call, *call.get("leaves", ()))
        if "remote_window_pool" in leaf
    }
    if not storages:
        return None
    if len(storages) > 1:
        raise CodegenError(
            "One FlagCX symmetric window exists per process, but cross-chip "
            f"reads span memory spaces {sorted(storages)}."
        )
    storage = storages.pop()
    pools = {str(pool["storage"]): pool for pool in root_binding["pools"]}
    pool = pools.get(storage)
    if pool is None:
        raise CodegenError(
            f"Cross-chip reads target memory space {storage!r}, which the entry "
            "runtime binding does not allocate as a pool."
        )
    if int(pool.get("scope_count", 1)) != 1:
        raise CodegenError(
            f"Cross-chip reads require a chip-scoped pool, but {storage!r} is replicated per {pool.get('scope')}."
        )
    return storage


def _attach_grid_barrier_axis_groups(
    entry_events: list[dict[str, object]],
    pipeline_schedule: Mapping[str, object] | None,
    mesh: Mapping[str, object],
) -> tuple[dict[str, object], ...]:
    """Validate axis-group barriers, attach symbols, and deduplicate globals."""

    event_lists = [entry_events]
    if pipeline_schedule is not None:
        event_lists = [
            pipeline_schedule["consumer_events"],
            pipeline_schedule["producer_events"],
            pipeline_schedule["auxiliary_events"],
        ]
        event_lists.extend(
            definition["schedule"][role]
            for definition in pipeline_schedule["device_functions"]
            for role in ("consumer_events", "producer_events", "auxiliary_events")
        )
    physical_axes = tuple(
        int(value["placement_axis"]) for value in mesh.get("mesh_axes", ()) if str(value["level"]) == "b"
    )
    hierarchy = tuple(int(value) for value in mesh.get("mesh_hierarchy", ()))
    axis_names = tuple(str(value) for value in mesh.get("mesh_axis_names", ()))
    groups: dict[tuple[int, ...], dict[str, object]] = {}
    seen_events: set[int] = set()
    for events in event_lists:
        for event in events:
            # consumer_events is also entry_events for a pipeline package.
            if id(event) in seen_events:
                continue
            seen_events.add(id(event))
            axes = tuple(
                int(value)
                for value in (
                    event.get("axis_group_axes", ())
                    if event.get("kind") == "barrier"
                    else event.get("barrier_axis_group_axes", ())
                )
            )
            if not axes:
                continue
            if tuple(sorted(set(axes))) != axes:
                raise CodegenError(f"Grid barrier axis-group axes must be sorted and unique: {axes}.")
            unknown = tuple(axis for axis in axes if axis not in physical_axes)
            if unknown:
                raise CodegenError(
                    f"Grid barrier axes {unknown} are not physical block axes of the launch mesh {physical_axes}."
                )
            if axes == physical_axes:
                axes = ()
                if event.get("kind") == "barrier":
                    event["axis_group_axes"] = ()
                else:
                    event["barrier_axis_group_axes"] = ()
                continue
            shape = tuple(hierarchy[axis] for axis in axes)
            key = "_".join(f"{axis}x{extent}" for axis, extent in zip(axes, shape, strict=True))
            event["barrier_axis_group_key"] = key
            groups[axes] = {
                "key": key,
                "axis_names_repr": repr(tuple(axis_names[axis] for axis in axes)),
                "shape_repr": repr(shape),
                "axes": axes,
                "shape": shape,
            }
    return tuple(groups[axes] for axes in sorted(groups))


def _instantiate_descriptor_requests(
    call: Mapping[str, object],
    storage_roots: Mapping[str, tuple[str, int]],
    descriptor_specs: list[Mapping[str, object]],
    call_path: tuple[str, ...],
) -> tuple[str, ...]:
    requests = call.get("host_tensor_descriptor_requests", ())
    if not isinstance(requests, (tuple, list)):
        raise CodegenError("TIR call host tensor descriptor requests must be a sequence.")
    result: list[str] = []
    for request in requests:
        if not isinstance(request, Mapping):
            raise CodegenError("TIR call host tensor descriptor request must be a mapping.")
        parameter = str(request.get("parameter", ""))
        local_source = str(request.get("source", ""))
        try:
            root_source, root_offset = storage_roots[local_source]
        except KeyError as error:
            raise CodegenError(
                f"TIR descriptor parameter {parameter!r} cannot resolve local "
                f"storage source {local_source!r} to an entry ABI root."
            ) from error
        kind = str(request.get("kind", ""))
        name = _descriptor_instance_name(call_path, parameter)
        expected = (
            {
                "parameter",
                "source",
                "kind",
                "offset_bytes",
                "dtype",
                "shape",
                "strides",
                "block_shape",
                "source_shape_axes",
                "padding",
            }
            if kind == "single"
            else {
                "parameter",
                "source",
                "kind",
                "dtype",
                "block_shape",
                "padding",
                "swizzle_mode",
                "entry_size_bytes",
                "entries",
            }
            if kind == "table"
            else None
        )
        if expected is None:
            raise CodegenError(f"Automatically generated descriptor {parameter!r} has unsupported kind {kind!r}.")
        fields = set(request)
        if "rebase_axis" in fields:
            expected = expected | {"rebase_axis"}
        if kind == "single" and request.get("storage") == "device":
            expected = expected | {"storage", "box_shape", "swizzle_mode"}
        if fields != expected:
            raise CodegenError(
                f"TIR descriptor request {parameter!r} fields differ: "
                f"missing={sorted(expected - fields)}, "
                f"unexpected={sorted(fields - expected)}."
            )
        if kind == "single":
            spec = {
                key: value
                for key, value in request.items()
                if key not in {"parameter", "source", "offset_bytes", "rebase_axis"}
            }
            spec.update(
                {
                    "name": name,
                    "source": root_source,
                    "offset_bytes": root_offset + int(request["offset_bytes"]),
                }
            )
        else:
            spec = _rebase_descriptor_table(request, parameter, root_offset, storage_roots, name, root_source)
        if isinstance(descriptor_specs, DescriptorResources):
            result.extend(descriptor_specs.bind(spec, request.get("rebase_axis")))
            continue
        if "rebase_axis" in request:
            raise CodegenError("Rebased descriptor calls require a DescriptorResources ABI.")
        # Legacy callers without an origin ABI can still intern exact views.
        identical = next(
            (
                value
                for value in descriptor_specs
                if {key: item for key, item in value.items() if key != "name"}
                == {key: item for key, item in spec.items() if key != "name"}
            ),
            None,
        )
        if identical is not None:
            result.append(str(identical["name"]))
            continue
        if any(str(value.get("name", "")) == name for value in descriptor_specs):
            raise CodegenError(f"Duplicate instantiated host tensor descriptor {name!r}.")
        descriptor_specs.append(spec)
        result.append(name)
    return tuple(result)


def _rebase_descriptor_table(request, parameter, root_offset, storage_roots, name, root_source):
    entries = request["entries"]
    if not isinstance(entries, (tuple, list)) or not entries:
        raise CodegenError(f"TIR descriptor table {parameter!r} requires entries.")
    rebased_entries = []
    for index, entry in enumerate(entries):
        if not isinstance(entry, Mapping):
            raise CodegenError(f"TIR descriptor table {parameter!r} entry {index} must be a mapping.")
        entry_expected = {
            "offset_bytes",
            "shape",
            "strides",
            "source_shape_axes",
        }
        entry_view_fields = {"source", "block_shape", "swizzle_mode"}
        if set(entry) not in (entry_expected, entry_expected | entry_view_fields):
            raise CodegenError(f"TIR descriptor table {parameter!r} entry {index} fields differ.")
        entry = dict(entry)
        entry_offset = root_offset
        if "source" in entry:
            local_entry_source = entry["source"]
            try:
                entry["source"], entry_offset = storage_roots[local_entry_source]
            except KeyError as error:
                raise CodegenError(
                    f"Tensor-map table {parameter!r} cannot resolve entry source {local_entry_source!r}."
                ) from error
        entry["offset_bytes"] = entry_offset + int(entry["offset_bytes"])
        rebased_entries.append(entry)
    spec = {
        key: value
        for key, value in request.items()
        if key not in {"parameter", "source", "entries", "rebase_axis"}
    }
    spec.update(
        {
            "name": name,
            "source": root_source,
            "entries": tuple(rebased_entries),
        }
    )
    return spec


def _descriptor_instance_name(call_path: tuple[str, ...], parameter: str) -> str:
    raw = "__".join((*call_path, parameter))
    stem = re.sub(r"[^a-zA-Z0-9_]+", "_", raw).strip("_").lower()
    if not stem:
        raise CodegenError("A host tensor descriptor requires a named call path.")
    if stem[0].isdigit():
        stem = f"call_{stem}"
    return f"_flagmega_{stem}_descriptor"
