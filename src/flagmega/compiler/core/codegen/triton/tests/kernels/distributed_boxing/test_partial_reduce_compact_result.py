# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""All-reduce writes every private destination, including broadcast owners."""

import pytest

from flagmega import ir as fm
from flagmega.artifacts import write_artifact
from flagmega.compiler import Compiler
from flagmega.runtime import load
from flagmega.compiler.core.codegen.triton.tests.distribution.test_rank_generic_mesh import _writers_per_shard
from .test_partial_reduce_local_abi import _abi, _prepare
from tests.devices import is_nvidia_sm90


@pytest.mark.parametrize("sharing_scope", ["chip", "block"])
def test_plain_result_addressing_uses_physical_sharing_not_distributed_storage_kind(sharing_scope):
    source = _abi(
        (1, 48), local_shape=(1, 3), storage_kind="compact_per_owner", coordinate_space="local",
        coordinates=("local_coord_0", "local_coord_1 + shard_coord_1 * 3"), axis_policies=({"kind": "broadcast"}, {
            "kind":
            "split", "stages": ({"hierarchy_axes": (1, ), "distribution": {"kind": "contiguous", "granularity": 3}}, )
        }), partial_axes=(0, ), owner_stride=3)
    result = _abi((1, 48), storage_kind="compact_local")
    result.update(distributed_type=None, memory_sharing_scope=sharing_scope)
    if sharing_scope == "block":
        leaf = _prepare((source, ), (result, ), ("gather_reduce_scatter", ))["leaves"][0]
        assert leaf["writer_active"] == "True"
        assert leaf["capacity"] == 48
        assert "boxing_offsets" in leaf["source_offset"]
    else:
        leaf = _prepare((source, ), (result, ), ("gather_reduce_scatter", ))["leaves"][0]
        writers = _writers_per_shard(leaf["writer_active"], (8, 16), (1, ))
        assert len(writers) == 16 and set(writers.values()) == {1}
        assert "shard_x" in leaf["result_offset"]
        assert leaf["capacity"] == 3


@pytest.mark.parametrize("storage_kind", ["compact_local", "compact_per_owner", "replicated_local"])
def test_matching_compact_result_writes_all_owners_without_canonical_writer_filter(storage_kind):
    source = _abi((1, 2), storage_kind="compact_per_owner", coordinate_space="local", partial_axes=(0, 1),
                  owner_stride=8, lane_count=4)
    result = _abi((1, 2), storage_kind=storage_kind,
                  coordinate_space="canonical_global" if storage_kind == "replicated_local" else "local",
                  owner_stride=8 if storage_kind == "compact_per_owner" else 0, lane_count=4)
    leaf = _prepare((source, ), (result, ), ("gather_reduce_scatter", ))["leaves"][0]
    assert leaf["writer_active"] == "True"
    assert leaf["partial_owner_count"] == 128
    assert "% 4" in leaf["result_offset"]


@pytest.mark.parametrize("partial_axes", [(0, 1), (0, ), (1, )])
@pytest.mark.parametrize("destination", ["preserved", "broadcast", "resharded"])
@pytest.mark.parametrize("split_kind", ["cyclic", "contiguous"])
@pytest.mark.gpu
def test_partial_reduce_into_block_local_result_then_local_consumer(tmp_path, partial_axes, destination, split_kind):
    torch = pytest.importorskip("torch")
    if not is_nvidia_sm90():
        pytest.skip("SM90 CUDA is required")
    placement = fm.Placement((2, 4), "yx", "bb")
    preserved_axes = tuple(axis for axis in range(2) if axis not in partial_axes)
    owners = 1
    for axis in partial_axes:
        owners *= placement.hierarchy[axis]
    rows = 9 if split_kind == "cyclic" else 12
    tensor = fm.tensor_type("float32", (rows, owners * 3))
    if not preserved_axes:
        outer = fm.SBP.broadcast()
    elif split_kind == "cyclic":
        outer = fm.SBP.split_block_cyclic(preserved_axes, 1)
    else:
        count = placement.hierarchy[preserved_axes[0]]
        outer = fm.SBP.split_contiguous(preserved_axes, rows // count)
    distributed = fm.DistributedType(tensor, (outer, fm.SBP.split_contiguous(partial_axes, 3)), placement)

    class Graph(fm.Module):

        def forward(self):
            value = self.input("value", tensor)
            local = fm.F.distributed.force_boxing(value, distributed)
            partial = fm.F.math.reduce_sum(local, axes=(1, ), keep_dims=True)
            if destination == "preserved":
                result_policies = partial.type.axis_policies
            elif destination == "broadcast":
                result_policies = (fm.SBP.broadcast(), fm.SBP.broadcast())
            else:
                result_policies = (fm.SBP.split_block_cyclic(partial_axes, 2), fm.SBP.broadcast())
            materialized_type = fm.DistributedType(partial.type.tensor, result_policies, placement)
            reduced = fm.F.distributed.force_boxing(partial, materialized_type, name="all_reduce")
            consumed = fm.F.math.silu(reduced)
            result = fm.F.distributed.force_boxing(consumed, consumed.type.tensor)
            self.function("main", (value, ), (result, ))

    module = Compiler().compile(
        Graph(
            dialect="distributed",
            stage="distribute",
            entry="main",
            metadata={"auto_distribution": {"placement": placement.to_data()}},
        ).build()).module
    descriptor = fm.verify_buffer_plan(module).buffer_map["all_reduce"]
    assert descriptor.distributed_storage_kind == fm.DistributedBufferStorageKind.COMPACT_LOCAL
    artifact = write_artifact(module, tmp_path / "artifact", target="nvidia-sm90", emit_executable=True)
    runtime = load(artifact, device="cuda:0")
    value = (torch.arange(rows * owners * 3, device="cuda").reshape(rows, owners * 3) % 13 - 6).float()
    expected = torch.nn.functional.silu(value.sum(-1, keepdim=True)).cpu()
    runtime.prepare(value)
    for _ in range(3):
        torch.testing.assert_close(runtime.run(value).cpu(), expected, rtol=2e-6, atol=2e-6)
