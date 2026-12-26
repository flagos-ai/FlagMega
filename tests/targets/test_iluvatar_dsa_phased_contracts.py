# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU compile, safeguard, and phase-expansion tests for BI-V150 phased DSA decode."""

from __future__ import annotations

from copy import deepcopy

import pytest

from flagmega.codegen.triton.renderers.attention.dsa import (
    _dsa_paged_attention_call,
)
from flagmega.errors import CodegenError
from flagmega.ir import (
    DistributedType,
    DType,
    Placement,
    SBPBroadCast,
    VectorType,
    tensor_type,
)
from flagmega.ir.schemas.states.paged_attention import PagedAttentionStateConfig
from flagmega.targets.iluvatar.bi_v150.target import IluvatarBiV150Target


from tests.targets.test_iluvatar_dsa_decode_phased import (
    _input_entry, _output_entry, _valid_phased_raw_call, _ws_entry,
)


def test_iluvatar_dsa_decode_phased_pv_d128_geometry():
    target = IluvatarBiV150Target()
    model = target.machine.triton_implementation_model()
    impl = model.implementation("tir.dsa_paged_attention.corex_decode_phased")
    assert impl is not None
    assert impl.parameters == {
        "token_tile": 64,
        "d_chunk": 128,
        "compute_num_warps": 4,
        "decode_schedule": "corex_decode_phased",
    }

    _, raw = _valid_phased_raw_call()
    encoded = _dsa_paged_attention_call(raw)
    assert encoded["token_tile"] == 64
    assert encoded["num_tiles"] == 33
    assert encoded["num_query_heads"] == 16
    assert encoded["num_kv_heads"] == 2
    assert encoded["heads_per_kv"] == 8
    assert "q_group_size" not in encoded
    assert "q_groups" not in encoded
    assert encoded["head_dim"] == 256
    assert encoded["d_chunk"] == 128
    assert encoded["d_chunks"] == 2
    assert encoded["corex_dsa_phases"] == (
        ("score", 16, 4),
        ("pv", 1056, 4),
        ("reduce", 32, 4),
    )

    warp_size = target.capability.warp_size
    assert warp_size == 64
    warps_d = encoded["d_chunk"] // warp_size
    warps_t = impl.parameters["compute_num_warps"] // warps_d
    assert (warps_t, warps_d) == (2, 2)
    assert encoded["token_tile"] % warps_t == 0
    assert encoded["token_tile"] // warps_t == 32

    d_chunks = encoded["d_chunks"]
    d_chunk = encoded["d_chunk"]
    num_tiles = encoded["num_tiles"]
    head_dim = encoded["head_dim"]
    num_heads = encoded["num_query_heads"]
    pv_grid = encoded["corex_dsa_phases"][1][1]
    assert pv_grid == 1056
    pv_triples = set()
    pv_slices = set()
    for pid in range(pv_grid):
        d_block = pid % d_chunks
        head_tile = pid // d_chunks
        head = head_tile // num_tiles
        tile_idx = head_tile % num_tiles
        pv_triples.add((head, tile_idx, d_block))
        start = head_tile * head_dim + d_block * d_chunk
        pv_slices.add((start, start + d_chunk))
    assert len(pv_triples) == num_heads * num_tiles * d_chunks
    assert pv_triples == {
        (h, t, b)
        for h in range(num_heads)
        for t in range(num_tiles)
        for b in range(d_chunks)
    }
    expected_slices = {
        (offset, offset + d_chunk)
        for offset in range(0, num_heads * num_tiles * head_dim, d_chunk)
    }
    assert pv_slices == expected_slices

    reduce_grid = encoded["corex_dsa_phases"][2][1]
    assert reduce_grid == 32
    reduce_reads = set()
    result_slices = set()
    for pid in range(reduce_grid):
        head = pid // d_chunks
        d_block = pid % d_chunks
        d_start = d_block * d_chunk
        result_start = head * encoded["result_head_stride"] + d_start
        result_slices.add((result_start, result_start + d_chunk))
        tile_base = head * (num_tiles * head_dim) + d_start
        for tile_idx in range(num_tiles):
            read_start = tile_base + tile_idx * head_dim
            reduce_reads.add((read_start, read_start + d_chunk))
    assert reduce_reads == pv_slices
    expected_result_slices = {
        (offset, offset + d_chunk)
        for offset in range(0, num_heads * head_dim, d_chunk)
    }
    assert result_slices == expected_result_slices


def test_corex_decode_phased_call_rejects_invalid_contracts():
    _, base_raw = _valid_phased_raw_call()
    encoded = _dsa_paged_attention_call(deepcopy(base_raw))
    assert encoded["corex_dsa_phased"] is True
    assert encoded["d_chunk"] == 128
    assert encoded["d_chunks"] == 2
    assert encoded["corex_dsa_phases"] == (
        ("score", 16, 4),
        ("pv", 1056, 4),
        ("reduce", 32, 4),
    )
    chunk_64 = deepcopy(base_raw)
    chunk_64["parameters"]["d_chunk"] = 64
    encoded_64 = _dsa_paged_attention_call(chunk_64)
    assert encoded_64["d_chunk"] == 64
    assert encoded_64["d_chunks"] == 4
    assert encoded_64["corex_dsa_phases"] == (
        ("score", 16, 4),
        ("pv", 2112, 4),
        ("reduce", 64, 4),
    )

    def mut_wrong_platform(raw):
        raw["platform"] = "nvidia"

    def mut_missing_platform(raw):
        raw.pop("platform", None)

    def mut_wrong_variant(raw):
        raw["variant"] = "decode"

    def mut_wrong_schedule(raw):
        raw["parameters"]["decode_schedule"] = "simt"

    def mut_online_bf16(raw):
        raw["semantic_attrs"]["probability_rounding"] = "online_bf16"

    def mut_compact_traversal(raw):
        raw["semantic_attrs"]["index_traversal"] = "compact"

    def mut_wrong_topk_width(raw):
        abi = _input_entry(raw, "topk")["buffers"][0]["abi"]
        abi["logical_shape"] = (1, 1024)
        abi["local_capacity_shape"] = (1, 1024)
        abi["distributed_type"] = DistributedType(
            tensor_type(DType.INT32, [1, 1024]),
            (SBPBroadCast(), SBPBroadCast()),
            Placement((1,), "x", "b"),
        ).to_data()

    def mut_wrong_heads(raw):
        wrong = DistributedType(
            tensor_type(VectorType(DType.BFLOAT16, (8,)), [1, 8, 32]),
            (SBPBroadCast(), SBPBroadCast(), SBPBroadCast()),
            Placement((1,), "x", "b"),
        ).to_data()
        for entry in (_input_entry(raw, "q"), _output_entry(raw, "result")):
            abi = entry["buffers"][0]["abi"]
            abi["logical_shape"] = (1, 8, 32)
            abi["local_capacity_shape"] = (1, 8, 32)
            abi["distributed_type"] = deepcopy(wrong)

    def mut_wrong_lanes(raw):
        abi = _input_entry(raw, "state")["buffers"][0]["abi"]
        abi["scalar_lane_shape"] = (4,)
        abi["scalar_lane_count"] = 4

    def mut_noncontiguous_query_stride(raw):
        abi = _input_entry(raw, "q")["buffers"][0]["abi"]
        abi["scalar_storage_strides"] = (8192, 512, 8)

    def mut_noncontiguous_result_stride(raw):
        abi = _output_entry(raw, "result")["buffers"][0]["abi"]
        abi["scalar_storage_strides"] = (8192, 512, 8)

    def mut_noncontiguous_topk_stride(raw):
        abi = _input_entry(raw, "topk")["buffers"][0]["abi"]
        abi["scalar_storage_strides"] = (4102, 2)

    def mut_pooled_state(raw):
        pooled = PagedAttentionStateConfig(
            num_layers=40,
            num_kv_heads=2,
            head_dim=256,
            block_size=256,
            num_blocks=16,
            lanes=8,
            cache_dtype=DType.BFLOAT16,
            pooled_ratio=4,
        ).ref_type
        _input_entry(raw, "state")["type"] = pooled.to_data()

    def mut_missing_workspace(raw):
        raw["workspaces"] = [item for item in raw["workspaces"] if item["formal"] != "tile_acc"]

    def mut_undersized_workspace(raw):
        abi = _ws_entry(raw, "scores")["buffers"][0]["abi"]
        abi["logical_shape"] = (16, 2050)
        abi["local_capacity_shape"] = (16, 2050)
        abi["active_shape_expressions"] = ("16", "2050")
        abi["scalar_storage_strides"] = (2050, 1)

    def mut_wrong_dtype_workspace(raw):
        abi = _ws_entry(raw, "slot_base")["buffers"][0]["abi"]
        abi["scalar_dtype"] = "int32"
        abi["dtype"] = "int32"
        abi["scalar_itemsize"] = 4

    def mut_block_scoped_workspace(raw):
        abi = _ws_entry(raw, "softmax_stats")["buffers"][0]["abi"]
        abi["memory_sharing_scope"] = "block"

    def mut_overlapping_workspaces(raw):
        scores_offset = _ws_entry(raw, "scores")["buffers"][0]["abi"]["pool_byte_offset"]
        _ws_entry(raw, "slot_base")["buffers"][0]["abi"]["pool_byte_offset"] = scores_offset

    def mut_workspace_overlaps_result(raw):
        ws = _ws_entry(raw, "scores")["buffers"][0]
        res = _output_entry(raw, "result")["buffers"][0]
        res["runtime_argument"] = ws["runtime_argument"]
        res["abi"]["pool_byte_offset"] = ws["abi"]["pool_byte_offset"]

    def mut_invalid_d_chunk(raw):
        raw["parameters"]["d_chunk"] = 48

    def mut_zero_d_chunk(raw):
        raw["parameters"]["d_chunk"] = 0

    def mut_oversized_d_chunk(raw):
        raw["parameters"]["d_chunk"] = 512

    def mut_bool_d_chunk(raw):
        raw["parameters"]["d_chunk"] = True

    def mut_stale_q_group_size(raw):
        raw["parameters"]["q_group_size"] = 8

    def mut_nonpositive_cache_stride(raw):
        abi = _input_entry(raw, "state")["buffers"][0]["abi"]
        strides = list(abi["scalar_storage_strides"])
        strides[0] = 0
        abi["scalar_storage_strides"] = tuple(strides)

    def mut_extra_workspace(raw):
        extra = deepcopy(_ws_entry(raw, "softmax_stats"))
        extra["formal"] = "extra_ws"
        raw["workspaces"].append(extra)

    mutators = (
        mut_wrong_platform,
        mut_missing_platform,
        mut_wrong_variant,
        mut_wrong_schedule,
        mut_online_bf16,
        mut_compact_traversal,
        mut_wrong_topk_width,
        mut_wrong_heads,
        mut_wrong_lanes,
        mut_noncontiguous_query_stride,
        mut_noncontiguous_result_stride,
        mut_noncontiguous_topk_stride,
        mut_pooled_state,
        mut_missing_workspace,
        mut_undersized_workspace,
        mut_wrong_dtype_workspace,
        mut_block_scoped_workspace,
        mut_overlapping_workspaces,
        mut_workspace_overlaps_result,
        mut_invalid_d_chunk,
        mut_zero_d_chunk,
        mut_oversized_d_chunk,
        mut_bool_d_chunk,
        mut_stale_q_group_size,
        mut_nonpositive_cache_stride,
        mut_extra_workspace,
    )
    for mutate in mutators:
        candidate = deepcopy(base_raw)
        mutate(candidate)
        with pytest.raises(CodegenError):
            _dsa_paged_attention_call(candidate)
