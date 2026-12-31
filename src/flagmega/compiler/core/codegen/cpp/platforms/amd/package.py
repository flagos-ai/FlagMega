# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""RDNA facts of the C++ backend: workgroup shape, LDS arena and launch scratch."""
from __future__ import annotations

import re
from collections.abc import Mapping

from flagmega.errors import CodegenError

# Eight wave32 per workgroup: a 64-workgroup resident grid keeps about six
# waves on every SIMD, enough to hide LPDDR latency without spilling VGPRs.
AMD_BLOCK_THREADS = 256

# Every device function is co-resident in one kernel, so kernels share one
# arena instead of summing their private __shared__ arrays. A kernel brackets
# its use with workgroup barriers.
LDS_ARENA_BYTES = 20 * 1024
# Activation rows from which one grid barrier is cheaper than every CTA quantizing all of them.
SPLIT_QUANTIZATION_ROWS = 4
# Weight bytes one CTA reads ahead; all CTAs together must stay well inside the 2 MB L2 cache.
PREFETCH_BYTES = 8 * 1024
LDS_ARENA_DECLARATION = (
    f"static __shared__ __attribute__((aligned(16))) unsigned char _ftt_lds_arena[{LDS_ARENA_BYTES}];"
)

_SCRATCH_ALIGNMENT = 128


def amd_compute_capability(architecture: str) -> list[int]:
    """(major, minor) as the HIP device properties report them: gfx1151 is 11.5."""
    if not architecture.startswith("gfx"):
        raise CodegenError(f"Unsupported AMD architecture {architecture!r}.")
    digits = architecture.removeprefix("gfx")
    if len(digits) < 3 or not digits[:-1].isdigit() or digits[-1] not in "0123456789abcdefABCDEF":
        raise CodegenError(f"Unsupported AMD architecture {architecture!r}.")
    return [int(digits[:-2]), int(digits[-2])]


def _arena_bytes(call: Mapping[str, object], descriptor: Mapping[str, object]) -> int:
    family = call.get("family")
    if family == "block_fp8":
        tokens = int(call.get("local_m") or 1)
        return int(call["k"]) * 5 // 4 if call.get("activation_quantization") == "ggml_q8_1" else 0
    if family == "gdn_recurrent" and call.get("variant") == "persistent" and int(call.get("local_m") or 1) > 1:
        tokens = int(call["local_m"])
        return 8 * tokens * (int(call["key_dim"]) + 1)
    if family == "greedy_sample" and call.get("variant") == "distributed_argmax":
        return 16 * int(descriptor["warps"])
    if family == "routed_bank_gate_up":
        return int(call["hidden_size"]) * 5 // 4
    if family == "routed_bank_down":
        return int(call["hidden_size"]) * int(call["routes"]) * 5 // 4
    if family == "dsa_paged_attention" and call.get("variant") == "prefill_rows":
        return 0
    if family == "dsa_paged_attention":
        heads, split = int(call["num_query_heads"]), int(descriptor["mesh_hierarchy"][call["cpp_split_axis"]])
        return 4 * heads * (int(descriptor["warps"]) * int(call["head_dim"]) + -(-int(call["topk_width"]) // split))
    if family == "qsa_indexer":
        return 8 * int(descriptor["block_threads"])
    return 0


def _quantize_rows_once(descriptor: dict[str, object], region) -> None:
    """Split the quantization of several activation rows over the CTAs when no producer published them."""
    for call in descriptor["render_calls"]:
        if (call["family"] != "block_fp8" or call.get("variant") != "simt"
                or {"cpp_gate", "cpp_collapse", "cpp_q8_source"} & call.keys()
                or call.get("activation_quantization") != "ggml_q8_1"):
            continue
        tokens, width = _q8_rows(call), int(call["k"])
        if tokens >= SPLIT_QUANTIZATION_ROWS:
            call["cpp_q8_private"] = region(f"q8_{call['symbol']}", tokens * width * 5 // 4)


def _validate_attention(call, descriptor) -> None:
    if call.get("variant") == "prefill_rows":
        return
    coordinates = call.get("global_head") or ""
    axes = [axis for axis, name in enumerate(("shard_y", "shard_x")) if name in coordinates]
    hierarchy = tuple(descriptor.get("mesh_hierarchy", ()))
    if (len(hierarchy) != 2 or len(axes) != 1 or not call.get("head_sharded") or int(call["head_dim"]) % 256
            or int(call["topk_stride"]) != 1 or int(call["query_dim_stride"]) != 8
            or int(call["result_dim_stride"]) != 8
            or int(call["query_head_stride"]) != int(call["head_dim"]) or call.get("query_value_type") != "tl.float32"
            or (int(call["global_query_heads"]) // int(call["num_kv_heads"])) % int(call["num_query_heads"])):
        raise CodegenError("AMD sparse attention needs whole query heads sharded over exactly one mesh axis.")
    # Tokens are split over the mesh axis that replicates the query heads.
    call["cpp_split_axis"] = 1 - axes[0]


def _q8_rows(call) -> int:
    """Token rows a producer publishes, or a consumer reads, one after another."""
    if call["family"] == "routed_bank_down":
        return 1
    return int(call.get("tokens") or call.get("local_m") or 1)


def _prefetch_weights(descriptor) -> None:
    """Read the first weights of the next projection while a CTA waits at the barrier before it."""
    calls = {call["symbol"]: call for call in descriptor.get("render_calls", ())}
    blocks, threads = int(descriptor["grid_total_blocks"]), int(descriptor["block_threads"])
    for function in descriptor.get("device_functions", ()):
        events = list(function["schedule"]["consumer_events"])
        for index, (barrier, event) in enumerate(zip(events, events[1:], strict=False)):
            call = calls.get(event.get("symbol"))
            if (
                (barrier["kind"], barrier.get("scope")) != ("barrier", "grid")
                or barrier.get("barrier_axis_group_key") is not None
                or call is None
                or call["family"] != "block_fp8"
            ):
                continue
            encoding = call.get("weight_encoding")
            if encoding not in ("Q4_0X8", "IQ4_XS"):
                continue
            block_bytes = 136 if encoding == "IQ4_XS" else 144
            row_bytes = int(call["k"]) // 256 * block_bytes
            segments, stride = 1, 0
            if "cpp_gate" in call:
                up_rank = int(call["cpp_gate"]["up_rank"])
                if up_rank % blocks != 0:
                    continue
                rows = up_rank // blocks
                offset = f"block_index * {rows * row_bytes}"
            elif "cpp_collapse" in call:
                width, segments = int(call["cpp_collapse"]["width"]), int(call["cpp_collapse"]["hc_count"])
                if width % blocks != 0:
                    continue
                rows, stride = width // blocks, width * row_bytes
                offset = f"block_index * {rows * row_bytes}"
            else:
                active_n = call.get("active_n")
                if active_n is not None:
                    try:
                        rows = int(active_n)
                    except (TypeError, ValueError):
                        continue
                else:
                    rows = int(call["local_n_capacity"])
                n_offsets_name = str((call.get("local_names") or {}).get("local_n_offsets", "local_n_offsets"))
                offset = re.sub(rf"\b{re.escape(n_offsets_name)}\b", "0", call["weight_row_offset"])
            nbytes = min(rows * row_bytes, PREFETCH_BYTES // segments, (threads - 32) * 128 // segments) // 128 * 128
            if nbytes:
                events[index] = {**barrier, "cpp_prefetch": {
                    "base": f"{call['weight']} + ({offset})", "segments": segments, "stride": stride, "bytes": nbytes}}
        function["schedule"]["consumer_events"] = events


def _validate_amd_dense_or_routing(call: dict[str, object], descriptor: dict[str, object], warps: int) -> bool:
    family = call.get("family")
    if family == "dense_matmul" and call.get("variant") == "gemv":
        rows = int(call["local_n_capacity"])
        row_warps = max(1, warps // rows)
        if int(call["local_k_capacity"]) % (128 * row_warps) != 0:
            raise CodegenError(
                f"AMD dense GEMV requires K divisible by {128 * row_warps}, got {call['local_k_capacity']}."
            )
        return True
    if family == "staged_routing" and call.get("variant") in ("portable", "local"):
        block_threads = int(descriptor["block_threads"])
        if int(call["capacity"]) != block_threads or int(call.get("k", 0)) > 32:
            raise CodegenError("AMD staged_routing/local requires capacity == block_threads and k <= 32.")
        return True
    return False


def _validate_amd_call(call: dict[str, object], descriptor: dict[str, object], warps: int, blocks: int, region) -> None:
    family = call.get("family")
    if call.get("variant") in ("q4_wmma", "sequence"):
        return  # prefill tiles and heads: ordinary CTAs with their own preconditions
    if family == "block_fp8":
        pairs = int(call["k"]) // 64
        if (int(call["k"]) % 256 or pairs & (pairs - 1) or pairs // 32 > warps
                or call.get("activation_quantization") not in {"ggml_q8_1", "none"}):
            raise CodegenError(f"AMD INT4 projection does not support K={call['k']}.")
        if "cpp_gate" in call and "cpp_q8_source" not in call:
            raise CodegenError("AMD fused HC gate projection requires a shared Q8 activation source.")
    elif _validate_amd_dense_or_routing(call, descriptor, warps):
        pass
    elif family in {"routed_bank_gate_up", "routed_bank_down"}:
        if int(call["expert_rows"]) * int(call["routes"]) % blocks or int(call["expert_rows"]) % blocks:
            raise CodegenError("AMD routed banks need a grid that divides the expert rows.")
        if family == "routed_bank_gate_up" and int(call["hidden_size"]) != 2048:
            raise CodegenError("AMD routed gate/up needs 2048 input features.")
        if family == "routed_bank_down" and (int(call["hidden_size"]) not in {256, 512, 1024, 2048}
                                             or int(call["routes"]) % (2048 // int(call["hidden_size"]))):
            raise CodegenError("AMD routed down needs whole warps of routes.")
    elif family == "gdn_recurrent":
        if (call.get("a_weight_encoding") or call.get("b_weight_encoding") or not call.get("qk_norm_add")
                or call.get("round_normalized_qk") or call.get("round_beta") or call.get("round_core")
                or int(call["local_m"]) > 8 or int(call["key_dim"]) % 128 or int(call["value_dim"]) % 32
                or int(call["value_dim"]) % int(call["local_capacity"])
                or str(call["active_values"]) != str(call["local_capacity"])):
            raise CodegenError("AMD GDN update needs dense gate projections and value rows of one head per CTA.")
        if int(call["local_m"]) > 1:
            # The tokens' core outputs all wait for one barrier; the IR scratch holds one token.
            call["cpp_core_offset"] = region(
                "gdn_core", 4 * int(call["local_m"]) * int(call["value_heads"]) * int(call["value_dim"]))
    elif family == "qsa_indexer":
        _configure_qsa_indexer_call(call, blocks, region)
    elif family == "dsa_paged_attention":
        _validate_attention(call, descriptor)
        if call.get("variant") != "prefill_rows":
            call["cpp_scratch_offset"] = region(
                "attention_partials",
                4 * int(call.get("tokens", 1)) * blocks * int(call["num_query_heads"]) * (int(call["head_dim"]) + 2))
    if _arena_bytes(call, descriptor) > LDS_ARENA_BYTES:
        raise CodegenError(f"{call.get('call')} exceeds the shared LDS arena.")


def _configure_qsa_indexer_call(call: dict[str, object], blocks: int, region) -> None:
    if (int(call["dim"]) != 128 or int(call["rotary_half"]) != 32 or int(call["page_size"]) % int(call["ratio"])
            or not call.get("can_rank") or int(call["budget"]) % int(call["ratio"])):
        raise CodegenError("AMD sparse index needs 128 key features with a 64-feature rotary prefix.")
    # A decode step of several tokens ranks its query rows side by side.
    toks = int(call.get("tokens", 1))
    rows = toks if 1 < toks <= blocks and toks < 16 else 1
    # A prefill chunk prepares the keys once and ranks four rows per CTA at a time.
    chunk = toks >= 16 and int(call["tokens"]) % 4 == 0 and blocks > 1
    winner_rows = blocks if chunk else rows
    block = int(call.get("query_block", 1))
    if block > 1 and (not chunk or int(call["tokens"]) % block):
        raise CodegenError("AMD shared QSA selection needs a prefill chunk of whole query blocks.")
    call["cpp_scratch_offset"] = region(
        "qsa_winners", 4 * winner_rows * int(call["budget"]) // int(call["ratio"]),
    )
    if chunk:
        call["cpp_prepared_offset"] = region("qsa_prepared", 2 * int(call["group_tile"]) * int(call["dim"]))
        call["cpp_row_keys_offset"] = region("qsa_row_keys", 4 * 4 * blocks * int(call["group_tile"]))
    if rows > 1:
        call["cpp_keys_offset"] = region("qsa_keys", 4 * rows * int(call["group_tile"]))


def configure_amd_entry(descriptor: dict[str, object]) -> None:
    """Validate the RDNA templates' preconditions and lay out launch scratch."""
    descriptor["amd_lds_arena"] = LDS_ARENA_DECLARATION
    warps, blocks = int(descriptor["warps"]), int(descriptor["grid_total_blocks"])
    scratch = descriptor.get("launch_scratch")
    cursor = int(scratch["nbytes"]) if scratch else 0
    regions: dict[str, tuple[int, int]] = {}

    def region(name: str, nbytes: int) -> int:
        # Calls of one family run in distinct barrier epochs and share a region.
        nonlocal cursor
        if scratch is None:
            raise CodegenError(f"{name} needs the resident-grid launch scratch.")
        if name not in regions or regions[name][1] < nbytes:
            cursor = -(-cursor // _SCRATCH_ALIGNMENT) * _SCRATCH_ALIGNMENT
            regions[name] = (cursor, nbytes)
            cursor += nbytes
        return regions[name][0]

    for call in descriptor.get("render_calls", ()):
        if call.get("family") == "gdn_recurrent":
            call["cpp_blocks"] = blocks
    if scratch is not None:
        _quantize_rows_once(descriptor, region)
        _prefetch_weights(descriptor)
        # Only the resident grid runs long enough to lose its own instructions from L2.
        descriptor["cpp_prefetch_code"] = blocks > 1 and warps >= 4
    for call in descriptor.get("render_calls", ()):
        _validate_amd_call(call, descriptor, warps, blocks, region)
    if scratch:
        descriptor["launch_scratch"] = {**scratch, "counter_nbytes": int(scratch["nbytes"]), "nbytes": cursor}
    render_calls = descriptor.get("render_calls", ())
    descriptor["amd_plan"] = {
        "lds_arena_bytes": LDS_ARENA_BYTES,
        "prefetch_code": bool(descriptor.get("cpp_prefetch_code", False)),
        "hc_fused_calls": sum(1 for c in render_calls if "cpp_gate" in c or "cpp_collapse" in c),
        "q8_shared_producers": sum(1 for c in render_calls if "cpp_q8_target" in c),
        "q8_shared_consumers": sum(1 for c in render_calls if "cpp_q8_source" in c),
        "q8_only_producers": sum(1 for c in render_calls if c.get("cpp_q8_only")),
        "q8_private_calls": sum(1 for c in render_calls if "cpp_q8_private" in c),
        "weight_prefetch_sites": sum(
            1
            for fn in descriptor.get("device_functions", ())
            for event in fn["schedule"]["consumer_events"]
            if "cpp_prefetch" in event
        ),
        "scratch_regions": sorted(regions.keys()),
    }
