# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""The AMD C++ backend reads the next projection's first weights while CTAs wait at a grid barrier."""

from flagmega.codegen.cpp.platforms.amd import package as amd


def _descriptor(call):
    barrier = {"kind": "barrier", "scope": "grid"}
    event = {"kind": "call", "symbol": call["symbol"]}
    return {"grid_total_blocks": 64, "block_threads": 256, "render_calls": [call],
            "device_functions": [{"schedule": {"consumer_events": [barrier, event]}}]}


def _projection(**extra):
    return {"symbol": "proj", "family": "block_fp8", "k": 2048, "weight": "w", "local_n_capacity": 192,
            "weight_row_offset": "(((local_n_offsets) + ((shard_x) * 192))) * 1152 + (0) * 1", **extra}


def test_barrier_before_a_projection_reads_its_first_rows():
    descriptor = _descriptor(_projection())
    amd._prefetch_weights(descriptor)
    barrier = descriptor["device_functions"][0]["schedule"]["consumer_events"][0]
    assert barrier["cpp_prefetch"] == {"base": "w + ((((0) + ((shard_x) * 192))) * 1152 + (0) * 1)",
                                       "segments": 1, "stride": 0, "bytes": amd.PREFETCH_BYTES}


def test_prefetch_respects_the_budget_and_skips_other_families(monkeypatch):
    monkeypatch.setattr(amd, "PREFETCH_BYTES", 0)
    descriptor = _descriptor(_projection())
    amd._prefetch_weights(descriptor)
    assert "cpp_prefetch" not in descriptor["device_functions"][0]["schedule"]["consumer_events"][0]
    descriptor = _descriptor({"symbol": "moe", "family": "routed_bank_down"})
    amd._prefetch_weights(descriptor)
    assert "cpp_prefetch" not in descriptor["device_functions"][0]["schedule"]["consumer_events"][0]


def test_collapse_projection_reads_every_stream():
    call = _projection(cpp_collapse={"width": 2048, "hc_count": 4}, k=8192)
    descriptor = _descriptor(call)
    amd._prefetch_weights(descriptor)
    prefetch = descriptor["device_functions"][0]["schedule"]["consumer_events"][0]["cpp_prefetch"]
    assert prefetch["segments"] == 4 and prefetch["stride"] == 2048 * 4608
    assert prefetch["bytes"] * 4 <= amd.PREFETCH_BYTES and prefetch["bytes"] % 128 == 0


def test_configure_amd_entry_and_package_record_attested_plan():
    descriptor = {
        "warps": 8,
        "grid_total_blocks": 64,
        "block_threads": 256,
        "launch_scratch": {"nbytes": 256},
        "render_calls": [],
        "device_functions": [],
    }
    amd.configure_amd_entry(descriptor)
    assert descriptor["amd_plan"] == {
        "lds_arena_bytes": amd.LDS_ARENA_BYTES,
        "prefetch_code": True,
        "hc_fused_calls": 0,
        "q8_shared_producers": 0,
        "q8_shared_consumers": 0,
        "q8_only_producers": 0,
        "q8_private_calls": 0,
        "weight_prefetch_sites": 0,
        "scratch_regions": [],
    }
    pkg = {
        "native_program_contexts": [
            {
                "entry_id": 0,
                "symbol": "p0",
                "render_calls": [
                    {
                        "family": "routed_bank_gate_up",
                        "variant": "q4_wmma",
                        "outputs": [{"buffers": [{"abi": {
                            "storage": "workspace", "pool_byte_offset": 0,
                            "scalar_itemsize": 4, "scalar_lane_count": 1, "logical_shape": [8, 512],
                        }}]}],
                    }
                ],
            },
            {
                "entry_id": 1,
                "symbol": "p1",
                "render_calls": [
                    {
                        "family": "routed_bank_down",
                        "variant": "q4_wmma",
                        "routes_per_token": 1,
                        "routes": 8,
                        "expert_rows": 2048,
                        "inputs": [{"buffers": [{"abi": {
                            "storage": "workspace", "pool_byte_offset": 0,
                            "scalar_itemsize": 4, "scalar_lane_count": 1, "logical_shape": [8, 512],
                        }}]}],
                        "outputs": [{"buffers": [{"abi": {
                            "storage": "workspace", "pool_byte_offset": 65536,
                            "scalar_itemsize": 4, "scalar_lane_count": 1, "logical_shape": [8, 2048],
                        }}]}],
                    }
                ],
            },
        ],
        "cpp_programs": {"invocations": [{"entry_id": 0}, {"entry_id": 1}]},
    }
    plan = amd.configure_amd_package(pkg)
    assert plan == {"fp16_mid_pairs": [[0, 1]], "fp16_routes_pairs": []}
    assert pkg["native_program_contexts"][0]["render_calls"][0]["cpp_fp16_mid"] is True
    assert pkg["native_program_contexts"][1]["render_calls"][0]["cpp_fp16_mid"] is True
