# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import pytest

from flagmega import ir
from flagmega.evaluator import PagedAttentionStateConfig


def test_hopper_rms_qkv_uses_a_distinct_staged_activation_contract():
    from flagmega.targets import NvidiaSm90Target

    model = NvidiaSm90Target().triton_implementation_model
    direct = model.implementation("tir.qkv_parallel_linear.packed_partial_gemv_tma_bk128_c4")
    staged = model.implementation("tir.qkv_parallel_linear.rms_packed_gemv_tma_bk128_c4")
    assert direct.parameters["direct_lhs"] is True
    assert staged.parameters["direct_lhs"] is False
    assert staged.parameters["stage_rms"] is True
    assert staged.transfer_pipeline.capacity == 4
    rhs, lhs = staged.shared_workspaces
    assert rhs.name == "rhs_stage"
    assert lhs.name == "lhs_stage"
    assert lhs.type.shape[-1].fixed_value == staged.contract["required_local_reduction_extent"]
    assert staged.transfer_pipeline.consumer_shared_workspace_indices == (1,)


def test_cache_front_hoists_rotary_tables_and_guards_the_advance_barrier():
    from flagmega.codegen.triton.templates import TritonTemplateRegistry

    partial = dict(
        storage="partial", owner="qkv_member", owner_stride=64, offset="qkv_pair",
        member="qkv_member", member_count=8, tree_depth=3, materialized_dtype="tl.bfloat16",
    )
    piece = dict(
        load=partial, partner=partial, active="True", dimension="qkv_pair",
        destination="query", offset="qkv_pair", table_offsets=("qkv_pair", "qkv_pair"),
    )
    call = dict(
        family="packed_qkv_cache_front", variant="decode", symbol="front",
        signature="partial, cosine, sine, lengths, block_table, slot_mapping, starts, layer, advance, query",
        layer_id="layer", advance_sequence="advance", reuse_slot_mapping=True,
        head_dim=64, block_size=256, max_slices=4, ordinal_expr="shard_index",
        cosine="cosine", sine="sine", sequence_lengths="lengths", block_table="block_table",
        slot_mapping="slot_mapping", query_start_loc="starts",
        projections=(dict(pieces=(piece,), ordinal="shard_index", slices=4, tile=32,
                          tile_extent=32, capacity=128, rotary=True, paired=False),),
    )
    source = TritonTemplateRegistry().render(
        "kernels/attention/packed_qkv_cache_front/decode.py.jinja",
        {"render_calls": (call,), "distributed_entry": False, "mesh_hierarchy": (1,)},
    )
    compile(source, "cache_front.py", "exec")
    assert source.index("qkv_sin0 = tl.load") < source.index("qkv_part0_0 = tl.load")
    assert 'tl.load(slot_mapping, eviction_policy="evict_last")' in source
    assert "if (advance) & ((layer) == 0):" in source
    assert "if (shard_index < 4) | (shard_index == 0):" in source
