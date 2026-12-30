# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0



from flagmega.ir.bufferization import (
    AllocationPolicy,
    AllocationStrategy,
    MemorySpace,
)
from flagmega.compiler.core.passes.tir.bufferize import (
    BufferizationOptions,
)


def _options(shared_bytes=8192, *, include_shared=True):
    maximum = (1 << 31) - 1
    spaces = [
        MemorySpace(
            "workspace",
            "device",
            256,
            maximum,
            AllocationStrategy.SAT,
            AllocationPolicy.GRANULARITY_ALIGNED,
            "function",
        ),
        MemorySpace(
            "rdata",
            "readonly_device",
            256,
            maximum,
            AllocationStrategy.LINEAR,
            AllocationPolicy.GRANULARITY_ALIGNED,
            "module",
        ),
    ]
    if include_shared:
        spaces.append(
            MemorySpace(
                "shared",
                "shared",
                16,
                shared_bytes,
                AllocationStrategy.SAT,
                AllocationPolicy.GRANULARITY_ALIGNED,
                "function",
            ))
    spaces.append(
        MemorySpace(
            "external",
            "external",
            1,
            maximum,
            AllocationStrategy.EXTERNAL,
            AllocationPolicy.GRANULARITY_ALIGNED,
            "external",
        ))
    return BufferizationOptions(tuple(spaces))


def test_pipeline_bands_fit_adjacent_workspaces_across_reusable_calls():
    from flagmega.compiler.core.passes.tir.bufferize.planner import _place_shared_pipeline_workspaces

    first, second, third, last = ("first", "second", "third", "last")
    sizes = {first: 64, second: 32, third: 80, last: 128}
    sequence = (first, second, third, first, second, third, last)
    offsets = _place_shared_pipeline_workspaces(
        {name: (size, 16) for name, size in sizes.items()},
        zip(sequence, sequence[1:]), 208,
    )
    for left, right in zip(sequence, sequence[1:]):
        assert (offsets[left] + sizes[left] <= offsets[right]
                or offsets[right] + sizes[right] <= offsets[left])
