# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Load source-composed rdata directly into the unchanged dense device ABI."""

from __future__ import annotations

from math import prod
from pathlib import Path

from flagmega.artifacts.source_layout import component_layouts, source_file
from flagmega.errors import ArtifactError

SOURCE_COPY_CHUNK_BYTES = 8 * 1024 * 1024
# Index arrays use int64. Bound the working set separately from direct file
# copies, which need no index arithmetic or intermediate allocation.
_GATHER_CHUNK_BYTES = 1024 * 1024


def _contiguous_source_copy(program, layouts, sources, destination_nbytes):
    """Prove a complete byte copy, without inspecting source payloads.

    The normal artifact validator remains responsible for source/program
    integrity. A nonempty map, transform, concat or partial owner needs the
    generic address kernel even if its total size matches a dense tensor.
    """
    shape = tuple(program["shape"])
    concat = tuple(program["concat_shape"])
    axis = program["axis"]
    if (len(layouts) != 1 or not shape
            or any(type(n) is not int or n <= 0 for n in shape)
            or type(axis) is not int or not 0 <= axis < len(concat)
            or any(type(n) is not int or n <= 0 for n in concat)
            or prod(concat) != prod(shape)
            or program["transforms"] not in ([], ())
            or len(program["operands"]) != 1):
        return None
    destination, component_shape, maps = layouts[0]
    if (any(type(n) is not int for n in component_shape)
            or tuple(component_shape) != shape or maps not in ([], ())):
        return None
    count = prod(shape)
    operand = program["operands"][0]
    source, offset = operand["source"], operand["offset"]
    if (any(type(n) is not int for n in
            (destination, destination_nbytes, source, offset, operand["nbytes"], operand["extent"]))
            or not 0 <= source < len(sources)
            or not 0 <= destination <= destination_nbytes - count
            or operand["nbytes"] != count or operand["extent"] != concat[axis]):
        return None
    source_nbytes = sources[source]["nbytes"]
    ranges = program["ranges"]
    if (type(source_nbytes) is not int or not 0 <= offset <= source_nbytes - count
            or len(ranges) != 1 or len(ranges[0]) != 2
            or any(type(n) is not int for n in ranges[0])
            or tuple(ranges[0]) != (destination, count)):
        return None
    # With no maps or transforms, a contiguous reshape preserves the flat
    # index. One full concat operand preserves it in the source as well.
    return source, offset, destination, count


def _copy_source_bytes(pool, source, source_offset, destination, count):
    """Keep the file view alive through each bounded, synchronous H2D copy."""
    for begin in range(0, count, SOURCE_COPY_CHUNK_BYTES):
        size = min(SOURCE_COPY_CHUNK_BYTES, count - begin)
        pool.narrow(0, destination + begin, size).copy_(
            source.narrow(0, source_offset + begin, size), non_blocking=False)


def byte_addresses(program, shape, maps, start, count):
    """Resolve source operands and byte offsets for a bounded output interval."""
    import numpy as np

    local = np.arange(start, start + count, dtype=np.int64)
    flat = np.zeros(count, dtype=np.int64)
    valid = np.ones(count, dtype=np.bool_)
    for axis, capacity in enumerate(shape):
        coord = local // prod(shape[axis + 1:]) % capacity
        if axis < len(maps):
            active, stages = maps[axis]
            valid &= coord < active
            for index, block, shards, stage_cap in stages:
                coord = (
                    coord + index * stage_cap
                    if block == 0
                    else (coord // block) * (shards * block) + index * block + coord % block
                )
        flat += coord * prod(program["shape"][axis + 1:])
    for transform in program["transforms"]:
        t_shape = transform["shape"]
        flat = sum((flat // prod(t_shape[axis + 1:]) % capacity) * transform["source_strides"][axis]
                   for axis, capacity in enumerate(t_shape))
    concat = program["concat_shape"]
    axis = program["axis"]
    trailing = prod(concat[axis + 1:])
    axis_coord = flat // trailing % concat[axis]
    prefix = np.concatenate(([0], np.cumsum([operand["extent"] for operand in program["operands"]])))
    child = np.searchsorted(prefix, axis_coord, side="right") - 1
    extent = np.diff(prefix)[child]
    address = ((flat // (concat[axis] * trailing)) * extent + axis_coord - prefix[child]) * trailing + flat % trailing
    return child, address, valid


def copy_source_bytes(pool, source_view, program, layouts):
    """Gather bytes from file-backed tensors and synchronously copy each chunk."""
    import torch

    for offset, shape, maps in layouts:
        size = prod(shape)
        for start in range(0, size, _GATHER_CHUNK_BYTES):
            count = min(_GATHER_CHUNK_BYTES, size - start)
            child, addresses, valid = byte_addresses(program, shape, maps, start, count)
            piece = torch.zeros(count, dtype=torch.uint8, device="cpu")
            for index, operand in enumerate(program["operands"]):
                selected = valid & (child == index)
                if selected.any():
                    indices = torch.from_numpy(operand["offset"] + addresses[selected])
                    piece[torch.from_numpy(selected)] = source_view(operand["source"]).index_select(0, indices)
            pool.narrow(0, offset + start, count).copy_(piece, non_blocking=False)


def _selected_physical_chunks(chunks, ranges):
    """Intersect verified writer chunks with every selected owner component."""
    merged = []
    for start, count in sorted(ranges):
        end = start + count
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        elif count:
            merged.append((start, end))
    position = 0
    for chunk in chunks:
        begin, end = chunk["offset"], chunk["offset"] + chunk["nbytes"]
        while position < len(merged) and merged[position][1] <= begin:
            position += 1
        current = position
        while current < len(merged) and merged[current][0] < end:
            start, stop = max(begin, merged[current][0]), min(end, merged[current][1])
            if start < stop:
                yield {**chunk, "offset": start, "nbytes": stop - start}
            if merged[current][1] > end:
                break
            current += 1
        position = current


def materialize_source_programs(programs, buffers, chip, index, size, pool, source_view):
    for program in programs:
        layouts = list(component_layouts(buffers[program["buffer"]], chip))
        direct = _contiguous_source_copy(program, layouts, index["sources"], size)
        if direct is not None:
            source, offset, destination, count = direct
            _copy_source_bytes(pool, source_view(source), offset, destination, count)
        else:
            copy_source_bytes(pool, source_view, program, layouts)


def _copy_packed_source_chunks(shared, buffer_ids, index, selected, buffers, chip, pool, host, size):
    if shared or buffer_ids is not None:
        virtual = {p["buffer"] for p in index["programs"]}
        ranges = ((offset, prod(shape)) for name in selected - virtual
                  for offset, shape, _ in component_layouts(buffers[name], chip))
        chunks = _selected_physical_chunks(index["segment_chunks"][chip], ranges)
    else:
        chunks = index["segment_chunks"][chip]
    for chunk in chunks:
        offset, count = chunk["offset"], chunk["nbytes"]
        if chunk.get("zero"):
            if shared:
                pool.narrow(0, offset, count).zero_()
            continue
        # This view owns no model-sized CPU staging storage. copy_ transfers
        # an already materialized range, bounded by the writer's chunk size.
        pool.narrow(0, offset, count).copy_(host.narrow(0, chip * size + offset, count))


def load_source_rdata(root, index, module, *, chip, device, pool=None, buffer_ids=None):
    """Read only physical chunks; fuse virtual views with the required H2D copy.

    The caller verifies payloads before invoking this loader. CPU is an
    explicitly selected reference target, never a CUDA failure fallback.
    """
    import torch

    from flagmega.ir import verify_buffer_plan

    root = Path(root)
    target = torch.device(device)
    size = int(index["segment_nbytes"])
    shared = pool is not None
    if shared:
        if (not isinstance(pool, torch.Tensor) or pool.dtype != torch.uint8
                or tuple(pool.shape) != (size,) or pool.device != target or not pool.is_contiguous()):
            raise ArtifactError("Readonly destination must be a matching contiguous byte pool.")
    else:
        pool = torch.zeros(size, dtype=torch.uint8, device=target)
    entries = {entry["buffer"]: entry for entry in index["entries"]}
    selected = set(entries) if buffer_ids is None else set(buffer_ids)
    if selected - set(entries):
        raise ArtifactError("Readonly selection contains an unknown entry.")
    buffers = verify_buffer_plan(module).buffer_map
    programs = [p for p in index["programs"] if p["buffer"] in selected]
    host = torch.from_file(str(root / index["image"]), shared=False, size=index["nbytes"], dtype=torch.uint8)
    _copy_packed_source_chunks(shared, buffer_ids, index, selected, buffers, chip, pool, host, size)
    if target.type not in {"cpu", "cuda"}:
        raise ArtifactError(f"Source-composed rdata does not support device {target}.")
    source_views = {}

    def source_view(source):
        if source not in source_views:
            descriptor = index["sources"][source]
            source_views[source] = torch.from_file(
                str(source_file(root, descriptor)), shared=False,
                size=descriptor["nbytes"], dtype=torch.uint8)
        return source_views[source]

    materialize_source_programs(programs, buffers, chip, index, size, pool, source_view)
    return pool
