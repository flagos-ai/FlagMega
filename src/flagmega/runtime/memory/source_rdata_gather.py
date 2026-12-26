# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Materialize source-backed readonly ranges on the selected device."""

from __future__ import annotations

from contextlib import ExitStack
from math import prod
from pathlib import Path

from flagmega.artifacts.source_layout import component_layouts, source_file
from flagmega.errors import ArtifactError
from flagmega.runtime.memory.source_rdata_windows import source_transfers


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

def _prefer_host_source_gather(root: Path) -> bool:
    import os

    if os.environ.get("FLAGMEGA_DISABLE_DIRECT_CUBIN") == "1":
        return False
    return (root / "assets" / "cubins" / "manifest.json").is_file()

def _materialize_program_via_host_gather(torch, np, pool, root, index, program, layouts) -> None:
    """Gather non-contiguous source rdata on CPU and copy to device without Triton."""
    from flagmega.runtime.memory.source_bank_storage import byte_addresses

    sources = [np.memmap(source_file(root, source), dtype=np.uint8, mode="r") for source in index["sources"]]
    try:
        for offset, shape, maps in layouts:
            total = prod(shape)
            for start in range(0, total, 1024 * 1024):
                count = min(1024 * 1024, total - start)
                child, addresses, valid = byte_addresses(program, shape, maps, start, count)
                piece = np.zeros(count, dtype=np.uint8)
                for i, operand in enumerate(program["operands"]):
                    selected = valid & (child == i)
                    piece[selected] = sources[operand["source"]][operand["offset"] + addresses[selected]]
                pool.narrow(0, offset + start, count).copy_(torch.from_numpy(piece), non_blocking=False)
    finally:
        for mm in sources:
            mm._mmap.close()

def _materialize_device_sources(torch, target, programs, buffers, chip, index, size, pool, source_view, np, root):
    from flagmega.runtime.memory.source_bank_storage import (
        _contiguous_source_copy,
        _copy_source_bytes,
        _ReadonlyRegistrationUnsupportedError,
        _RegisteredFile,
    )
    from flagmega.runtime.memory.source_rdata import PINNED_SOURCE_LIMIT

    use_host_gather = _prefer_host_source_gather(root)
    gather_source_bytes = None
    with torch.cuda.device(target):
        for program in programs:
            layouts = list(component_layouts(buffers[program["buffer"]], chip))
            direct = _contiguous_source_copy(program, layouts, index["sources"], size)
            if direct is not None:
                source, offset, destination, count = direct
                _copy_source_bytes(pool, source_view(source), offset, destination, count)
                continue
            if not use_host_gather and gather_source_bytes is None:
                try:
                    from flagmega.runtime.memory.source_rdata_kernel import (
                        gather_source_bytes as triton_gather_source_bytes,
                    )

                    gather_source_bytes = triton_gather_source_bytes
                except ImportError:
                    use_host_gather = True
            if use_host_gather:
                _materialize_program_via_host_gather(torch, np, pool, root, index, program, layouts)
                continue
            shape = tuple(layouts[0][1])
            maps = layouts[0][2]
            stages = tuple(tuple((block, shards, capacity) for _, block, shards, capacity in axis[1]) for axis in maps)
            rows = []
            for _, other_shape, owner_maps in layouts:
                other_stages = tuple(
                    tuple((block, shards, capacity) for _, block, shards, capacity in axis[1]) for axis in owner_maps
                )
                if tuple(other_shape) != shape or other_stages != stages:
                    raise ArtifactError("Readonly source owner components have incompatible static geometry.")
                rows.append([value for active, stage_list in owner_maps
                             for value in (active, *(stage[0] for stage in stage_list))])
            parameters = torch.tensor(rows or [[]], dtype=torch.int64, device=target)
            offsets = torch.tensor([layout[0] for layout in layouts], dtype=torch.int64, device=target)
            extents = [operand["extent"] for operand in program["operands"]]
            prefix = torch.tensor([0, *np.cumsum(extents).tolist()], dtype=torch.int64, device=target)
            stage_counts = tuple(len(axis) for axis in stages)
            stage_begin = tuple(sum(stage_counts[:axis]) for axis in range(len(stages)))
            flat_stages = tuple(stage for axis in stages for stage in axis)
            transforms = program["transforms"]
            transform_counts = [len(transform["shape"]) for transform in transforms]
            transform_begin = tuple(sum(transform_counts[:i]) for i in range(len(transforms)))
            for transfer in source_transfers(program, layouts, index["sources"], budget=PINNED_SOURCE_LIMIT):
                with ExitStack() as stack:
                    source_bases = []
                    staged_windows = []
                    stack.callback(staged_windows.clear)
                    for window in transfer.windows:
                        length = window.end - window.begin
                        try:
                            mapping = _RegisteredFile(source_file(root, index["sources"][window.source]),
                                                      window.begin, length)
                        except _ReadonlyRegistrationUnsupportedError:
                            view = source_view(window.source)
                            staged_windows.append(torch.empty(length, dtype=torch.uint8, device=target))
                            _copy_source_bytes(staged_windows[-1], view, window.begin, 0, length)
                            source_bases.append(staged_windows[-1].data_ptr() - window.begin)
                        else:
                            stack.callback(mapping.close)
                            source_bases.append(mapping.device_pointer - mapping.offset)
                    # All transfers finish before registered or staged windows are released,
                    # including when allocation or a later launch raises.
                    stack.callback(torch.cuda.synchronize, target)
                    addresses = torch.tensor([
                        [0 if slot is None else source_bases[slot] + operand["offset"]
                         for operand, slot in zip(program["operands"], row, strict=True)]
                        for row in transfer.window_indices
                    ], dtype=torch.uint64, device=target)
                    gather_source_bytes[((transfer.count + 1023) // 1024, transfer.owner_end - transfer.owner_begin)](
                        pool, addresses, prefix, offsets[transfer.owner_begin:transfer.owner_end],
                        parameters[transfer.owner_begin:transfer.owner_end], transfer.start, transfer.count,
                        SHAPE=shape, GLOBAL_SHAPE=tuple(program["shape"]),
                        LOCAL_STRIDES=tuple(prod(shape[axis + 1:]) for axis in range(len(shape))),
                        GLOBAL_STRIDES=tuple(prod(program["shape"][axis + 1:]) for axis in range(len(shape))),
                        STAGE_COUNTS=stage_counts, STAGE_BEGIN=stage_begin,
                        STAGE_BLOCKS=tuple(stage[0] for stage in flat_stages),
                        STAGE_SHARDS=tuple(stage[1] for stage in flat_stages),
                        STAGE_CAPACITIES=tuple(stage[2] for stage in flat_stages),
                        TRANSFORM_BEGIN=transform_begin,
                        TRANSFORM_END=tuple(
                            begin + count for begin, count in zip(transform_begin, transform_counts, strict=True)
                        ),
                        TRANSFORM_DIMS=tuple(dim for transform in transforms for dim in transform["shape"]),
                        TRANSFORM_OUTPUT_STRIDES=tuple(
                            prod(transform["shape"][axis + 1 :])
                            for transform in transforms
                            for axis in range(len(transform["shape"]))
                        ),
                        TRANSFORM_SOURCE_STRIDES=tuple(
                            stride for transform in transforms for stride in transform["source_strides"]
                        ),
                        PARAMS=parameters.shape[1],
                        CONCAT=tuple(program["concat_shape"]),
                        AXIS=program["axis"],
                        OPERANDS=len(extents),
                        UNIFORM=extents[0] if len(set(extents)) == 1 else 0,
                        SEARCH_STEPS=(len(extents) + 1).bit_length(),
                        TRAILING=prod(program["concat_shape"][program["axis"] + 1:]),
                        COMPONENT_NBYTES=prod(shape), BLOCK=1024,
                    )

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
