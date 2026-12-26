# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Regression tests for 3-bucket host staging, cold-expert auto-promotion, and DP4A 3+3+2 head planes."""

from __future__ import annotations
import struct
from types import SimpleNamespace
import pytest
import torch
from flagmega.errors import RuntimeContractError
from flagmega.evaluator.providers.math import evaluate_block_scaled_mat_mul
from flagmega.evaluator.providers.nn.quantized import evaluate_pack_int8_weight
from flagmega.ir import DType, Module, tensor_type
from flagmega.ir.ops.math.block_scaled_matmul import BlockScaledMatMul
from flagmega.ir.ops.tensors.transform_weight_storage import TransformWeightStorage
from flagmega.ir.schemas.shape_bucket import BINDING_KEY, SPECULATIVE_VERIFY_ROLE, ShapeBucketSpec
from flagmega.runtime.memory.expert_cache import (
    cache_tables,
    repack_resident_for_kv_borrowing,
)
from flagmega.runtime.programs.multi_bucket_runtime import HostStagedMultiBucketRuntime


def test_pack_and_evaluate_dp4a_3_3_2_planes_exact_roundtrip():
    torch.manual_seed(0)
    n, k, block_k = 64, 256, 32
    w_bf16 = torch.randn((n, k), dtype=torch.bfloat16)
    x_f32 = torch.randn((1, k), dtype=torch.float32)

    pack_attrs_dense = TransformWeightStorage.normalize_attrs(
        {"transform": "int8", "options": {"block_k": block_k, "scale_dtype": "float16", "rounding": "ggml_q8_0", "bit_planes": False}}
    )
    pack_attrs_dp4a = TransformWeightStorage.normalize_attrs(
        {"transform": "int8", "options": {"block_k": block_k, "scale_dtype": "float16", "rounding": "ggml_q8_0", "bit_planes": "dp4a_3_3_2"}}
    )
    ctx = SimpleNamespace(torch=torch, torch_dtype=lambda dt: getattr(torch, dt.value))
    dense_codes, dense_scales = evaluate_pack_int8_weight(
        TransformWeightStorage, SimpleNamespace(attrs=pack_attrs_dense), (w_bf16,), ctx,
    )
    dp4a_codes, dp4a_scales = evaluate_pack_int8_weight(
        TransformWeightStorage, SimpleNamespace(attrs=pack_attrs_dp4a), (w_bf16,), ctx,
    )
    assert torch.equal(dense_scales, dp4a_scales)
    assert dp4a_codes.shape == (n, k) and dp4a_codes.dtype == torch.uint8

    mm_dense_attrs = BlockScaledMatMul.normalize_attrs({
        "weight_block_n": 1, "weight_block_k": block_k,
        "activation_quantization": "none", "output_data_type": "float32", "int8_plane_screen": False,
    })
    mm_dp4a_attrs = BlockScaledMatMul.normalize_attrs({
        "weight_block_n": 1, "weight_block_k": block_k,
        "activation_quantization": "none", "output_data_type": "float32", "int8_plane_screen": "dp4a_3_3_2",
    })
    out_type = tensor_type(DType.FLOAT32, (1, n))
    y_dense = evaluate_block_scaled_mat_mul(
        BlockScaledMatMul,
        SimpleNamespace(attrs=mm_dense_attrs, type=out_type),
        (x_f32, dense_codes, dense_scales),
        ctx,
    )
    y_dp4a = evaluate_block_scaled_mat_mul(
        BlockScaledMatMul,
        SimpleNamespace(attrs=mm_dp4a_attrs, type=out_type),
        (x_f32, dp4a_codes, dp4a_scales),
        ctx,
    )
    assert torch.equal(y_dense, y_dp4a)

def test_repack_resident_for_kv_borrowing_promotes_cold_experts_cleanly(tmp_path):
    slot_bytes = 256
    layout = SimpleNamespace(num_layers=2, num_experts=8, top_k=2, slot_bytes=slot_bytes)
    layer_rec = struct.Struct("<18q")
    exp_rec = struct.Struct("<2q")

    # 5 resident + 3 cold per layer (total 10 resident, 6 cold).
    descs = []
    pairs = []
    res_cursor = cold_cursor = 0
    for _layer in range(layout.num_layers):
        res_size = 5 * slot_bytes
        cold_size = 3 * slot_bytes
        fields = [0] * 18
        fields[2:6] = [res_cursor, res_size, cold_cursor, cold_size]
        descs.append(layer_rec.pack(*fields))
        for e in range(8):
            if e < 5:
                pairs.append(exp_rec.pack(e * slot_bytes, -1))
            else:
                pairs.append(exp_rec.pack(-1, (e - 5) * slot_bytes))
        res_cursor += res_size
        cold_cursor += cold_size

    # Write a v1 profile ranking cold expert (layer=1, exp=5) and (layer=0, exp=6) hottest among cold.
    prof_path = tmp_path / "profile.prof"
    order = (
        [(0, e) for e in range(5)]
        + [(1, e) for e in range(5)]
        + [(1, 5), (0, 6), (0, 5), (1, 6), (0, 7), (1, 7)]
    )
    raw = struct.pack("<5I", 1, 2, 8, 16, len(order)) + b"".join(struct.pack("<HH", l, e) for l, e in order)
    prof_path.write_bytes(raw)

    tables = {"layer_desc": b"".join(descs), "expert_offsets": b"".join(pairs)}
    plan = repack_resident_for_kv_borrowing(
        layout, tables,
        trim_slots=0, reclaim_slots=2, cold_bytes=cold_cursor,
        promote_slots=2, dynamic_slots=2,
        victim_layers=((3, 4), (3, 4)), profile_path=str(prof_path),
    )
    assert len(plan["promotions"]) == 2
    assert plan["resident_bytes"] == (10 + 2) * slot_bytes
    assert len(plan["reclaim_plan"]) == 2

    # Verify promoted experts are now resident with valid offsets and cache_tables validates cleanly.
    new_pairs = list(exp_rec.iter_unpack(plan["tables"]["expert_offsets"]))
    assert new_pairs[1 * 8 + 5][0] >= 0  # (layer=1, exp=5) promoted
    assert new_pairs[0 * 8 + 6][0] >= 0  # (layer=0, exp=6) promoted
    assert new_pairs[0 * 8 + 5][0] == -1  # still cold
    cache_data, _ = cache_tables(
        layout, plan["tables"]["expert_offsets"], 0x100000, cold_cursor,
        extended_descriptors=plan["tables"]["layer_desc"],
        dynamic_slots=2, victim_layers=((3, 4), (3, 4)),
        shadow_base=plan["next_shadow_offset"],
    )
    assert len(cache_data) > len(plan["tables"]["expert_offsets"])

def test_host_staged_multi_bucket_validates_tri_bucket_and_rejects_gaps():
    def _make_bucket(bid, idx, lo, hi, mode, ws_bytes):
        spec = SimpleNamespace(id=bid, index=idx, fix_var_map={}, role=None)
        desc = {
            "id": bid,
            "ranges": {"tokens": [lo, hi]},
            "runtime_dim_symbols": [] if lo == hi else ["tokens"],
            "execution_mode": mode,
            "workspace_nbytes": ws_bytes,
            "workspace_pools": {"workspace": {"offset": 0, "nbytes": ws_bytes, "alignment": 256}},
        }
        rt = SimpleNamespace(_expert_bank=None, buffer_plan=SimpleNamespace(buffers=()),
                             ir_module=SimpleNamespace(metadata={}))
        return spec, desc, rt

    b_dec = _make_bucket("decode", 0, 1, 1, "cuda_graph", 4096)
    b_short = _make_bucket("prefill_short", 1, 2, 256, "eager_dynamic", 1024 * 1024)
    b_long = _make_bucket("prefill", 2, 257, 8192, "eager_dynamic", 64 * 1024 * 1024)

    manifest = {
        "anchor_bucket_id": "decode",
        "target": "nvidia-sm120",
        "shared_readonly": {"segment_nbytes": 0},
        "max_workspace_nbytes": 64 * 1024 * 1024,
        "host_staging": {
            "tables": [{"host_shape": [1, 2048], "host_dtype": "bfloat16"}],
            "token_embedding": {"host_shape": [1, 2048], "width": 2048},
        },
        "buckets": [b_dec[1], b_short[1], b_long[1]],
    }
    abi = {"arguments": [], "dim_bounds": {"tokens": {"min": 1, "max": 8192}}}
    runtime = HostStagedMultiBucketRuntime(
        None, manifest, Module(dialect="high_level", stage="imported", entry="main"), abi,
        [(b_dec[0], b_dec[2]), (b_short[0], b_short[2]), (b_long[0], b_long[2])],
    )
    assert runtime._prefill_bucket_ids == ("prefill_short", "prefill")
    assert runtime.max_prefill_tokens == 8192
    plans = runtime._build_prefill_borrow_plans()
    assert plans["prefill_short"]["total_bytes"] < plans["prefill"]["total_bytes"]

    # Non-contiguous gap [2, 128] + [257, 8192] must be rejected.
    b_gap = _make_bucket("prefill_short", 1, 2, 128, "eager_dynamic", 1024 * 1024)
    bad_manifest = {**manifest, "buckets": [b_dec[1], b_gap[1], b_long[1]]}
    with pytest.raises(RuntimeContractError, match="contiguous prefill interval"):
        HostStagedMultiBucketRuntime(
            None, bad_manifest, Module(dialect="high_level", stage="imported", entry="main"), abi,
            [(b_dec[0], b_dec[2]), (b_gap[0], b_gap[2]), (b_long[0], b_long[2])],
        )

@pytest.mark.parametrize("legacy", [False, True])
def test_transactional_host_staging_bucket_selection(legacy):
    intervals = (
        [("decode", 1, 1, None), ("verify", 8, 8, SPECULATIVE_VERIFY_ROLE), ("prefill", 2, 2048, None)]
        if legacy else [("small_t", 1, 16, SPECULATIVE_VERIFY_ROLE), ("prefill", 17, 2048, None)]
    )
    buckets, descriptors = [], []
    for index, (name, low, high, role) in enumerate(intervals):
        mode = "eager_dynamic" if name == "prefill" else "cuda_graph"
        spec = ShapeBucketSpec(index, name, {"tokens": (low, high)}, {}, mode, role)
        metadata = {"speculative_state_abi": 1, BINDING_KEY: {"role": role}}
        buckets.append((spec, SimpleNamespace(ir_module=SimpleNamespace(metadata=metadata))))
        descriptors.append({
            "id": name, "ranges": {"tokens": [low, high]}, "execution_mode": mode,
            "runtime_dim_symbols": [] if low == high else ["tokens"],
        })
    runtime = HostStagedMultiBucketRuntime(
        None, {"anchor_bucket_id": "prefill", "buckets": descriptors}, None,
        {"arguments": [], "dim_bounds": {"tokens": [1, 2048]}}, buckets,
    )
    assert runtime.has_dflash2_verify
    assert runtime._small_t_bucket_id == ("decode" if legacy else "small_t")
    assert runtime._verify_bucket_id == ("verify" if legacy else "small_t")
    assert runtime.select_bucket({"tokens": 1}) == runtime._small_t_bucket_id
    assert runtime.select_bucket({"tokens": 8}) == ("prefill" if legacy else "small_t")
    assert runtime.select_bucket({"tokens": 16}) == ("prefill" if legacy else "small_t")
    assert runtime.select_bucket({"tokens": 17}) == "prefill"
