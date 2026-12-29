# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""The AMD C++ backend reads the next projection's first weights while CTAs wait at a grid barrier."""

from flagmega.compiler.core.codegen.cpp.platforms.amd import package as amd


def _descriptor(call):
    barrier = {"kind": "barrier", "scope": "grid"}
    event = {"kind": "call", "symbol": call["symbol"]}
    return {"grid_total_blocks": 64, "block_threads": 256, "render_calls": [call],
            "device_functions": [{"schedule": {"consumer_events": [barrier, event]}}]}


def _projection(**extra):
    return {"symbol": "proj", "family": "block_fp8", "weight_encoding": "Q4_0X8", "k": 2048, "weight": "w",
            "local_n_capacity": 192,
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
    # Unencoded FP8 projections, axis-group barriers, and tail-sharded projections must not prefetch.
    fp8_desc = _descriptor(_projection(weight_encoding=None))
    amd._prefetch_weights(fp8_desc)
    assert "cpp_prefetch" not in fp8_desc["device_functions"][0]["schedule"]["consumer_events"][0]
    axis_desc = _descriptor(_projection())
    axis_desc["device_functions"][0]["schedule"]["consumer_events"][0]["barrier_axis_group_key"] = "x"
    amd._prefetch_weights(axis_desc)
    assert "cpp_prefetch" not in axis_desc["device_functions"][0]["schedule"]["consumer_events"][0]
    tail_desc = _descriptor(_projection(active_n="tl.minimum(192, 1000 - shard_x * 192)"))
    amd._prefetch_weights(tail_desc)
    assert "cpp_prefetch" not in tail_desc["device_functions"][0]["schedule"]["consumer_events"][0]


def test_collapse_projection_reads_every_stream():
    call = _projection(cpp_collapse={"width": 2048, "hc_count": 4}, k=8192)
    descriptor = _descriptor(call)
    amd._prefetch_weights(descriptor)
    prefetch = descriptor["device_functions"][0]["schedule"]["consumer_events"][0]["cpp_prefetch"]
    assert prefetch["segments"] == 4 and prefetch["stride"] == 2048 * 4608
    assert prefetch["bytes"] * 4 <= amd.PREFETCH_BYTES and prefetch["bytes"] % 128 == 0


def test_configure_amd_entry_records_attested_plan():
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
