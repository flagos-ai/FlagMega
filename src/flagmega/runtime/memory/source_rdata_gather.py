# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Materialize source-backed readonly ranges on the selected device."""

from __future__ import annotations

from math import prod

from flagmega.artifacts.source_layout import component_layouts
from flagmega.runtime.memory.source_rdata_kernel import copy_source_bytes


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
    from flagmega.runtime.memory.source_bank_storage import _contiguous_source_copy, _copy_source_bytes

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
