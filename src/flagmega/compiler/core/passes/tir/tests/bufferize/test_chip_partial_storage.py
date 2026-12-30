# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""A cooperative chip partial has one complete component, not CTA fragments."""

import pytest
from flagmega import ir as fm
from flagmega.compiler.core.passes.tir.bufferize.planner import _distributed_storage_kind
from flagmega.compiler.core.codegen.triton.tests.distribution.test_rank_generic_mesh import _writers_per_shard


@pytest.mark.parametrize("scope,partial_axis,role,chip_images,expected", [
    (fm.MemorySharingScope.CHIP, 0, "value", True, fm.DistributedBufferStorageKind.COMPACT_PER_CHIP),
    (fm.MemorySharingScope.CHIP, 1, "value", True, fm.DistributedBufferStorageKind.COMPACT_PER_OWNER),
    (fm.MemorySharingScope.BLOCK, 0, "value", True, fm.DistributedBufferStorageKind.COMPACT_LOCAL),
    (fm.MemorySharingScope.CHIP, 0, "function_argument", True, fm.DistributedBufferStorageKind.COMPACT_PER_OWNER),
    (fm.MemorySharingScope.CHIP, 0, "value", False, fm.DistributedBufferStorageKind.COMPACT_PER_OWNER),
])
def test_scope_and_partial_owners_select_distinct_physical_representations(scope, partial_axis, role, chip_images,
                                                                           expected):
    placement = fm.Placement((4, 8, 16), "cyx", "cbb")
    kind = fm.DistributedType(fm.tensor_type("bfloat16", (1, 128)), (fm.SBP.broadcast(), ) * 2, placement,
                              partial=fm.SBPPartial((partial_axis, )))
    actual = _distributed_storage_kind(kind, "workspace", role, function_pool=True, function_pool_sharing_scope=scope,
                                       rdata_chip_sharding=chip_images)
    assert actual == expected


@pytest.mark.parametrize("block_axes,expected", [((), 0), ((1, ), 2), ((2, ), 5), ((1, 2), 37)])
def test_remote_component_projection_ignores_chip_and_broadcast_block_replicas(block_axes, expected):
    from flagmega.compiler.core.codegen.triton.layout.distributed import _physical_component_owner

    placement = fm.Placement((4, 8, 16), "cyx", "cbb")
    policy = fm.SBP.split_contiguous(block_axes) if block_axes else fm.SBP.broadcast()
    kind = fm.DistributedType(fm.tensor_type("bfloat16", (1, 4096)), (fm.SBP.broadcast(), policy), placement,
                              partial=fm.SBPPartial((0, )))
    abi = {"storage_kind": "compact_per_chip", "distributed_type": kind.to_data()}
    expression = _physical_component_owner(abi, ("3", "2", "5"), placement.hierarchy)
    assert eval(expression, {"__builtins__": {}}) == expected


def test_chip_compact_writer_populates_every_partial_device_component():
    from flagmega.compiler.core.codegen.triton.layout.distributed import _canonical_writer_active

    placement = fm.Placement((4, 8, 16), "cyx", "cbb")
    kind = fm.DistributedType(fm.tensor_type("float32", (1, 4096)), (fm.SBP.broadcast(), fm.SBP.split_contiguous(
        (2, ))), placement, partial=fm.SBPPartial((0, )))
    abi = {"storage_kind": "compact_per_chip", "distributed_type": kind.to_data()}
    writers = _writers_per_shard(_canonical_writer_active(abi), placement.hierarchy, (0, 2))
    assert len(writers) == 4 * 16 and set(writers.values()) == {1}
