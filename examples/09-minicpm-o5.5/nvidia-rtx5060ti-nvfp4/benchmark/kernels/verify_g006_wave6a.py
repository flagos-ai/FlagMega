#!/usr/bin/env python3
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Measure Wave 6A kernels and audit the deployed SM120 paths on GPU 0."""

import argparse
from collections import defaultdict
from functools import cache, partial
import gc
import json
import os
from pathlib import Path
import re
import sqlite3
import subprocess
import sys
from time import perf_counter
from unittest.mock import patch

import torch
import triton
import triton.language as tl
from verify_g004_wave4a import (
    DEPTH, DEVICE, HIDDEN, INTER, SLAB, SLOT_BYTES, TOP_K, bank, resources, spill_free, time_twice, verify_drafter,
)
from verify_g005_wave5a import SHAPES

from flagmega.compiler.ops.matmul.codegen.triton.kernels.platforms.nvidia.sm120 import nvfp4
from flagmega.compiler.ops.moe.codegen.triton.kernels.platforms.nvidia.sm120 import nvfp4_moe_prefill as moe
from flagmega.ir.formats.weight_storage import swizzle_block_scale
from flagmega.runtime import load
from flagmega.runtime.host_staged import verify_head
from flagmega.serving.speculative.dspark_head import load_dspark_head
from flagmega.serving.speculative.drafter_config import CompiledDrafterConfig

ROOT = Path(__file__).resolve().parents[5]
ASSETS = Path("/mnt/home-nas/resource/ml/flagmega-minicpm-o55-local")


def projection(tokens, shape, schedules, *, layers=1):
    n, k, splits, residual, column_scale = shape
    widths = tuple(hi - lo for lo, hi in zip((0, *splits[:-1]), splits)) if splits else ()
    a = torch.randint(256, (tokens, k // 2), dtype=torch.uint8, device=DEVICE)
    sa = torch.randint(40, 65, (tokens, k // 16), dtype=torch.uint8, device=DEVICE)
    weights = []
    for _ in range(layers):
        b = torch.randint(256, (n, k // 2), dtype=torch.uint8, device=DEVICE)
        sb = torch.randint(40, 65, (n, k // 16), dtype=torch.uint8, device=DEVICE)
        weights.append((b, swizzle_block_scale(sb, n, k // 16).contiguous()))
    out = torch.empty((tokens, n), dtype=torch.bfloat16, device=DEVICE)
    skip = torch.randn_like(out) if residual else None
    col = torch.randn(n, device=DEVICE) if column_scale else None
    parts = tuple(torch.empty((tokens, w), dtype=out.dtype, device=DEVICE) for w in widths) if splits else ()

    def launch(schedule, weight):
        bm, bn, bk, warps, stages = schedule
        wm, wn = 1, 1
        rm, rn = bm // 16, bn // 8
        while wm * wn < warps:
            if rn > rm:
                wn, rn = wn * 2, max(1, rn // 2)
            else:
                wm, rm = wm * 2, max(1, rm // 2)
        grid = (triton.cdiv(tokens, bm) * triton.cdiv(n, bn),)
        return nvfp4.nvfp4_dot_scaled_matmul[grid](
            a, sa, *weight, out, tokens, 0.0625, n, k, bm, bn, bk, wm, wn, stages, 1 if tokens <= 16 else 8,
            True, False, n % bn == 0, n, tl.bfloat16, SINGLE_M=tokens <= bm,
            Residual=skip, residual_stride=n if residual else 0, HAS_RESIDUAL=residual,
            ColumnScale=col, SplitOutputs=parts or None, SPLIT_ENDS=splits or None, SPLIT_STRIDES=widths or None,
            num_warps=warps, num_stages=stages,
        )

    def replay(schedule):
        for weight in weights:
            launch(schedule, weight)

    def values():
        return parts or (out,)

    launch(schedules[0], weights[0])
    ref = tuple(value.clone() for value in values())
    report = []
    for schedule in schedules:
        kernel = launch(schedule, weights[0])
        diff = max(float((value.float() - expected.float()).abs().max())
                   for value, expected in zip(values(), ref, strict=True))
        report.append({"tile_warps_stages": schedule, "max_abs_diff": diff, "resources": resources(kernel),
                       "ms": time_twice(partial(replay, schedule), repeats=20), "layers": layers})
    return report


def check_projections():
    result, failures = {}, []
    for name, limit in (("attention_input", 1.35), ("attention_output", 0.60), ("linear_input", None)):
        tests = result[name] = projection(8192, SHAPES[name], [(128, 128, 128, 4, 2), (128, 128, 128, 8, 3)])
        chosen = tests[1]
        if chosen["max_abs_diff"] or not spill_free(chosen["resources"]) or (limit and max(chosen["ms"]) > limit):
            failures.append(f"{name} prefill projection")
    for name in ("shared_input", "attention_output"):
        for tokens in (1, 4, 8):
            schedules = [(16, 64, 256, 4, 2), (16, 32, 256, 4, 2), (16, 16, 256, 2, 2)]
            if name == "shared_input":
                schedules.append((16, 32, 1024, 4, 1))
            tests = result[f"{name}.T{tokens}"] = projection(tokens, SHAPES[name], schedules, layers=40)
            chosen = tests[-1] if name == "shared_input" else tests[1]
            if chosen["max_abs_diff"] or not spill_free(chosen["resources"]):
                failures.append(f"{name} T={tokens} numerics/resources")
            if name == "shared_input" and max(chosen["ms"]) > 0.30:
                failures.append(f"{name} T={tokens} latency")
    return result, failures


def check_moe():
    tokens, experts = 8192, 256
    routes = tokens * TOP_K
    weights, = bank(1, experts)
    for offset in (0, SLAB):
        end = offset + INTER * (HIDDEN // 2 + HIDDEN // 16)
        weights[:, end:end + 4].view(torch.float32).fill_(1 / 32)
    slots = torch.arange(experts, device=DEVICE, dtype=torch.int64) * SLOT_BYTES
    offsets = torch.arange(experts + 1, device=DEVICE, dtype=torch.int32) * (routes // experts)
    task_offsets = offsets // 64
    expert_map = torch.arange(experts, device=DEVICE, dtype=torch.int32).repeat_interleave(routes // (64 * experts))
    tasks = torch.cat((task_offsets, expert_map))
    source = torch.arange(tokens, device=DEVICE, dtype=torch.int32).repeat(TOP_K)
    route = torch.arange(TOP_K, device=DEVICE, dtype=torch.int32).repeat_interleave(tokens)
    scores = torch.softmax(torch.randn(tokens, TOP_K, device=DEVICE), dim=1)
    codes = torch.randint(256, (tokens, HIDDEN // 2), device=DEVICE, dtype=torch.uint8)
    scales = torch.full((tokens, HIDDEN // 16), 56, device=DEVICE, dtype=torch.uint8)
    globals_ = torch.full((tokens,), 1 / 16, device=DEVICE)
    act = torch.empty((routes, INTER), dtype=torch.bfloat16, device=DEVICE)
    act_codes = torch.empty((routes, INTER // 2), dtype=torch.uint8, device=DEVICE)
    act_scales = torch.empty((routes, INTER // 16), dtype=torch.uint8, device=DEVICE)
    act_globals = torch.full((routes,), 1 / 16, device=DEVICE)

    def gate(fused):
        return moe.grouped_gate_up_swiglu_bf16[(routes // 64 * (INTER // 64),)](
            weights, weights, slots, offsets, source, codes, scales, globals_, act_codes if fused else act,
            0, SLAB, experts, INTER, HIDDEN, 64, 64, 128, 2, STAGE_MODE=1, TaskOffsets=tasks,
            DIRECT_RESIDENT_GRID=True, ActScales=act_scales if fused else None, ACT_PRE_SCALE=16.0 if fused else 0.0,
            num_warps=4, num_stages=2, maxnreg=208,
        )

    gate(False)
    gate_usage = resources(gate(True))
    groups = act.float().view(routes, INTER // 16, 16)
    ref_scales = (groups.abs().amax(dim=2) * (16.0 / 6.0)).clamp_max(448).to(torch.float8_e4m3fn)
    scale_matches = torch.equal(ref_scales.view(torch.uint8), act_scales)
    del groups

    def down(accum, *, candidate, bf16=False):
        accum.zero_()
        grid = (routes // 64 * (HIDDEN // 128),) if candidate else (144,)
        return moe.grouped_down_fp4[grid](
            weights, weights, slots, offsets, source, route, scores, act_codes, act_scales,
            None if candidate else act_globals, accum, 2 * SLAB, experts, TOP_K, HIDDEN, INTER,
            64 if candidate else 32, 128 if candidate else 64, 128 if candidate else 256, 2,
            2 if candidate else 1, 2 if candidate else 4, STAGE_MODE=1, TaskOffsets=tasks,
            DIRECT_RESIDENT_GRID=candidate, ACT_PRE_SCALE=16.0 if candidate else 0.0, BF16_ATOMIC=bf16,
            num_warps=4, num_stages=2,
        )

    fixed = torch.empty((tokens, HIDDEN), dtype=torch.int32, device=DEVICE)
    down(fixed, candidate=False)
    expected = fixed.float() / 65536
    denom = torch.linalg.vector_norm(expected)
    failures = []
    report = {"fused_gate_up_resources": gate_usage, "activation_scale_bit_exact": scale_matches,
              "zero_fill_included_in_down_ms": True, "layers": DEPTH,
              "routing": "uniform, 256 resident experts, eight routes per token, 8192 tokens"}
    for mode in ("s32", "bf16x2"):
        bf16 = mode == "bf16x2"
        accum = torch.empty_like(fixed, dtype=torch.bfloat16) if bf16 else fixed
        launch = partial(down, accum, candidate=True, bf16=bf16)
        kernel = launch()
        result = accum.float() if bf16 else accum.float() / 65536
        relative_l2 = float(torch.linalg.vector_norm(result - expected) / denom)
        reference = accum.clone()
        deterministic = True
        for _ in range(3):
            launch()
            deterministic &= torch.equal(reference, accum)

        def stack(launch=launch):
            for _ in range(DEPTH):
                launch()

        usage = resources(kernel)
        runs = time_twice(stack, repeats=3)
        instruction = "add.noftz.bf16x2" if bf16 else "add.s32"
        report[mode] = {"resources": usage, "relative_l2": relative_l2, "bitwise_deterministic": deterministic,
                        "down_stage_1_ms": runs, "reduction_ptx": any(
                            "red." in line and instruction in line for line in kernel.asm["ptx"].splitlines()
                        )}
        if not spill_free(usage) or relative_l2 >= 1e-2:
            failures.append(f"MoE {mode} numerics/resources")
        if mode == os.environ.get("FLAGMEGA_MOE_PREFILL_DOWN_ATOMIC", "s32"):
            if not deterministic or max(runs) > 55:
                failures.append(f"MoE {mode} default determinism/latency")
    if not scale_matches or not spill_free(gate_usage):
        failures.append("MoE fused gate-up quantization/spill gate")
    return report, failures


@cache
def verify_artifact(path):
    command = [sys.executable, "-m", "flagmega", "artifact", "verify", str(path), "--json"]
    result = subprocess.run(command, capture_output=True, text=True, check=True)
    record = json.loads(result.stdout)
    if record["artifact"]["codegen_backend"] != "triton" or any(path.rglob("*.cu")):
        raise ValueError(f"Expected an all-Triton artifact at {path}.")
    return {"command": command, "verified": record["ok"]}


def measure_verify_width(argmax, expected, rows, tokens, vocab):
    results = torch.empty(tokens, dtype=torch.int32, device=DEVICE)
    kernels = {}
    screen_calls = []
    launch = verify_head.launch_helper_kernel

    def record(symbol, *arguments, **kwargs):
        kernel = launch(symbol, *arguments, **kwargs)
        kernels[symbol] = kernel
        if ".screen3_" in symbol:
            screen_calls.append(partial(launch, symbol, *arguments, **kwargs))
        return kernel

    count, matched = 0, 0
    for start in range(0, len(rows) - tokens + 1, tokens):
        hidden, truth = rows[start:start + tokens], expected[start:start + tokens]
        seeds = torch.stack(((truth + 7) % vocab, truth), dim=1).contiguous()
        for candidate in (None, seeds):
            argmax(hidden, candidate, results)
            count += tokens
            matched += int((truth == results).sum())
    run = partial(argmax, rows[:tokens], None, results)
    with patch.object(verify_head, "launch_helper_kernel", record):
        run()
    audit = {name: resources(kernel) for name, kernel in kernels.items()}
    return {"argmax_matches": matched, "rows": count, "ms": time_twice(run, repeats=28),
            "screen_ms": time_twice(screen_calls[0], repeats=28), "resources": audit}


def read_head_weights(artifact):
    manifest = json.loads((artifact / "artifact.json").read_text())
    decode = next(bucket for bucket in manifest["buckets"] if bucket["id"] == "small_t")
    head_key = decode["metadata"]["dflash_head_key"]
    index_file = artifact / "assets" / "rdata.index.json"
    index = json.loads(index_file.read_text())
    image = torch.from_file(str(index_file.parent / index["image"]), size=index["nbytes"], dtype=torch.uint8)
    weights = []
    for field in ("codes", "scales"):
        key = f"{head_key}.{field}"
        entry, = (record for record in index["entries"]
                  if record["key"] == key or record["key"].startswith(f"{key}.reshard."))
        raw = image.narrow(0, entry["offset"], entry["nbytes"])
        weights.append(raw.view(getattr(torch, entry["dtype"])).reshape(entry["shape"]).to(DEVICE))
    return tuple(weights)


def check_heads(args):
    verified = verify_artifact(args.target_artifact)
    weights = read_head_weights(args.target_artifact)
    vocab, width = weights[0].shape
    fixture = torch.load(args.hidden_cases, weights_only=True) if args.hidden_cases else None
    rows = fixture["hidden"].float().flatten(0, 1)[:32] if fixture else torch.randn(32, width)
    rows = rows.to(DEVICE).contiguous()
    argmax, logits = verify_head.bind_sm120_dp4a3_verify_head(*weights, max_tokens=8)
    expected = logits(rows).argmax(dim=1).int()
    report, failures = {"target_verified": verified, "verify": {}, "draft_vocab": {}}, []
    for tokens in range(1, 9):
        record = report["verify"][tokens] = measure_verify_width(argmax, expected, rows, tokens, vocab)
        if record["rows"] != record["argmax_matches"] or any(
                not spill_free(usage) for usage in record["resources"].values()):
            failures.append(f"T={tokens} exact Q8 argmax/spills")
        limit = {4: 0.65, 8: 0.85}.get(tokens)
        if limit and max(record["screen_ms"]) > limit:
            failures.append(f"T={tokens} three-bit screen latency")
        if limit and max(record["ms"]) > limit:
            failures.append(f"T={tokens} complete verify head latency")
    draft = args.drafter / "draft"
    config = CompiledDrafterConfig.from_source(json.loads((draft / "artifact.json").read_text())["metadata"]["dflash2_config"])
    anchors = fixture["anchors"].tolist() if fixture else [123 + index for index in range(16)]
    states = fixture["hidden"] if fixture else torch.randn(len(anchors), config.draft_tokens, width)
    states = states.to(DEVICE, torch.bfloat16).contiguous()
    reference = None
    for n in (96, 48, 32):
        size = n * 1024
        vocab_path = args.assets / f"draft_vocab_{n}k.pt"
        with patch.dict(os.environ, FLAGMEGA_DSPARK_DRAFT_VOCAB_SIZE=str(size),
                        FLAGMEGA_DSPARK_DRAFT_VOCAB_PATH=str(vocab_path)):
            head = load_dspark_head(args.drafter, config, torch.device(DEVICE), verify_head_weights=lambda: weights)
        bound = torch.empty_like(states[0])
        head.bind_hidden(bound)
        observed = []
        for anchor, hidden in zip(anchors, states, strict=True):
            bound.copy_(hidden)
            observed.append(head.select(anchor, bound)[0])
        if reference is None:
            reference = observed
        matches = sum(a == b and b >= 0 for a_row, b_row in zip(observed, reference, strict=True)
                      for a, b in zip(a_row, b_row, strict=True))
        compared = sum(token >= 0 for row in reference for token in row)
        # The production graph reads a pre-bound output and a device anchor. Time its kernels here.
        timing = time_twice(head._walk, repeats=32)
        report["draft_vocab"][n] = {"graph_ms": timing, "vocabulary": size, "matches_vs_96k": matches,
                                   "evaluated_rows_vs_96k": compared, "path": str(vocab_path)}
        del head
    if max(report["draft_vocab"][48]["graph_ms"]) > 0.40:
        failures.append("48K draft head latency")
    return report, failures


def check_drafter(path):
    for role in ("commit", "commit_step"):
        verify_artifact(path / role)
    result = verify_drafter(path)
    draft = path / "draft"
    paths = (draft / "program_sources").glob("*.py")
    manifest = json.loads((draft / "artifact.json").read_text())
    codegen_paths = list(paths) or [draft / item["path"] for item in manifest["codegen"].get("program_sources", ())]
    source = "\n".join(path.read_text() for path in codegen_paths)
    result["amax_launch_present"] = "_nvfp4_amax_partials(" in source
    failures = []
    if not source or result["amax_launch_present"]:
        failures.append("Could not establish that drafter omits per-tensor amax")
    result["register_spill_bytes"] = sum(r["spill_load"] + r["spill_store"] for r in result["resources"].values())
    if max(result["gpu_ms"]) > 0.55 or result["register_spill_bytes"]:
        failures.append("Draft GPU latency/spills")
    return result, failures


def profile_cuda(run, label, *, trace_nvtx=False):
    if trace_nvtx:
        with torch.cuda.nvtx.range(label):
            value = run()
            torch.cuda.synchronize()
        return value, {"nvtx_range": label, "kernel_ms": {}}
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                           torch.profiler.ProfilerActivity.CUDA]) as profile:
        value = run()
        torch.cuda.synchronize()
    gpu = [event for event in profile.events() if event.device_type == torch.autograd.DeviceType.CUDA]
    if not gpu:
        return value, {"kernel_ms": {}, "h2d_ms": None, "exposed_h2d_ms": None,
                       "capture_error": "No CUDA activities in the Kineto trace."}
    kernel_ms = {}
    kernels, copies = [], []
    copy_streams = defaultdict(list)
    for event in gpu:
        name = event.name
        interval = (event.time_range.start, event.time_range.end)
        if "HtoD" in name:
            copies.append(interval)
            copy_streams[event.device_resource_id].append(interval)
        elif name.startswith("flagmega_"):
            kernels.append(interval)
            kernel_ms[name] = kernel_ms.get(name, 0.0) + event.time_range.elapsed_us() / 1000
    busy_ms = union_ms(kernels)
    by_stream = {
        stream: {"copies": len(intervals), "h2d_ms": union_ms(intervals),
                 "exposed_h2d_ms": union_ms(kernels + intervals) - busy_ms}
        for stream, intervals in copy_streams.items()
    }
    return value, {"kernel_ms": kernel_ms, "h2d_ms": union_ms(copies), "h2d_by_stream": by_stream,
                   "exposed_h2d_ms": union_ms(kernels + copies) - busy_ms}


def union_ms(intervals):
    end, total = 0.0, 0.0
    for start, stop in sorted(intervals):
        total += max(0.0, stop - max(start, end))
        end = max(end, stop)
    return total / 1000


def packaged_kernels(runtime, bucket):
    backend = runtime.bucket_runtime(bucket)
    stager = getattr(backend, "_cold_stager", None)
    prepared = list(backend._prepared)
    if stager is not None:
        for _, prefix, resident, cold in stager.groups.values():
            prepared.extend((prefix, *resident, *(entry for bank in cold for entry in bank)))
    return {
        item.compiled_kernel.metadata.name: item.compiled_kernel
        for item in prepared if item is not None and getattr(item, "compiled_kernel", None) is not None
    }


def check_packaged(args):
    from flagmega.runtime.offload.stager import ColdExpertPrefillStager

    if args.verified_target is None:
        verified = verify_artifact(args.target_artifact)
    else:
        receipt = json.loads(args.verified_target.read_text())
        manifest = json.loads((args.target_artifact / "artifact.json").read_text())
        if (not receipt.get("ok") or receipt.get("command") != "artifact.verify"
                or receipt.get("artifact") != manifest or manifest.get("codegen_backend") != "triton"
                or any(args.target_artifact.rglob("*.cu"))):
            raise ValueError("The CLI verification receipt does not match the requested Triton artifact.")
        verified = {"receipt": str(args.verified_target), "verified": True}
    report = {"artifact": verified}
    failures = []
    runtime = load(args.target_artifact, device=DEVICE, trust_verified=True)
    plan = {}
    begin = ColdExpertPrefillStager.begin_prefill

    def record_staging(stager, compute, active_tokens, **options):
        lookahead = begin(stager, compute, active_tokens, **options)
        plan[active_tokens] = {"banks": stager.num_banks, "slots": stager.stage_slots,
                               "initial_batches": len(stager._lookahead["in_flight"]) if lookahead else 0}
        return lookahead

    try:
        state = runtime.create_state()
        logits, next_token = runtime.create_outputs()
        output = torch.empty_like(next_token)
        long_prompt = json.loads(args.long_prompts.read_text())["p8k"]
        short_prompt = json.loads(args.prompts.read_text())["p2048"] if args.prompts else long_prompt[:2048]
        prompts = {len(prompt): torch.tensor(prompt, dtype=torch.int64) for prompt in (short_prompt, long_prompt)}
        probes = report["probes"] = {}

        def prefill(count, *, require_logits=False):
            runtime.prefill_into(logits, next_token, prompts[count], state, require_logits=require_logits)
            return runtime.read_next_token(next_token, state)

        def decode(token, destination):
            runtime.run_into(logits, destination, token, state, require_logits=False)
            return runtime.read_next_token(destination, state)

        if args.trace_nvtx:
            torch.cuda.cudart().cudaProfilerStart()
        with patch.object(ColdExpertPrefillStager, "begin_prefill", record_staging):
            for count in (2048, 8192):
                runtime.reset_state(state, preserve_graphs=True)
                prefill(count, require_logits=True)
                if not torch.isfinite(logits).all():
                    failures.append(f"p{count} finite logits")
                decode(next_token, output)
                probe = probes[count] = {"runs": []}
                for run_id in range(2):
                    runtime.reset_state(state, preserve_graphs=True)
                    first, forward = profile_cuda(partial(prefill, count), f"wave6a.p{count}.{run_id}.prefill",
                                                  trace_nvtx=args.trace_nvtx)
                    tail = getattr(runtime._decode, "_tail_borrow", None)
                    pending = tail.workspace_restore_pending if tail is not None else None
                    second, step = profile_cuda(partial(decode, next_token, output), f"wave6a.p{count}.{run_id}.decode",
                                                 trace_nvtx=args.trace_nvtx)
                    runtime.reset_state(state, preserve_graphs=True)
                    start = perf_counter()
                    unprofiled_first = prefill(count)
                    ttft_ms = 1000 * (perf_counter() - start)
                    probe["runs"].append({"prefill": forward, "first_decode": step, "first_two": [first, second],
                                          "unprofiled_first": unprofiled_first, "ttft_ms": ttft_ms,
                                          "restore_pending_at_first_token": pending})
                probe["staging"] = plan.get(count)
        if args.trace_nvtx:
            torch.cuda.cudart().cudaProfilerStop()
        names = {"program_7": 18, "program_21": 14, "program_28": 6, "down_stage_1": 55}
        kernel_data = packaged_kernels(runtime, "prefill")
        decode_data = packaged_kernels(runtime, "small_t")
        audited = report["kernel_resources"] = {}
        for part, limit in names.items():
            pattern = re.compile(rf"flagmega_main_.*{part}$")
            usage = {name: resources(kernel) for name, kernel in kernel_data.items() if pattern.fullmatch(name)}
            audited[part] = usage
            runs = [sum(ms for name, ms in run["prefill"]["kernel_ms"].items() if pattern.fullmatch(name))
                    for run in probes[8192]["runs"]]
            report.setdefault("packaged_p8k_ms", {})[part] = runs
            if not usage or not all(spill_free(u) for u in usage.values()):
                failures.append(f"Packaged p8k {part} resources")
            if not args.trace_nvtx and any(not 0 < ms <= limit for ms in runs):
                failures.append(f"Packaged p8k {part} latency/activity coverage")
        key = "flagmega_main_program_13"
        runs = [run["first_decode"]["kernel_ms"].get(key) for run in probes[8192]["runs"]]
        report["packaged_small_t_program_13_ms"] = runs
        if key in decode_data:
            audited["small_t_program_13"] = resources(decode_data[key])
        if key not in decode_data or not spill_free(audited["small_t_program_13"]):
            failures.append("Packaged small_t program_13 resource coverage")
        if not args.trace_nvtx and any(ms is None or ms > 0.30 for ms in runs):
            failures.append("Packaged small_t program_13 latency/activity coverage")
        if args.trace_nvtx:
            report["gpu_timings"] = "See the separately validated Nsight Systems CUDA trace."
        if probes[8192]["staging"] != {"banks": 4, "slots": 32, "initial_batches": 4}:
            failures.append("p8192 did not queue four 32-slot banks")
        if not probes[2048]["staging"] or probes[2048]["staging"]["initial_batches"]:
            failures.append("p2048 did not take sparse offload")
        if any(run["restore_pending_at_first_token"] is not False for probe in probes.values() for run in probe["runs"]):
            failures.append("Decode began with borrowed experts pending")
    finally:
        runtime.close()
    return report, failures


def check_nsys_trace(path):
    report, failures = {}, []
    with sqlite3.connect(path) as db:
        ranges = db.execute(
            "select coalesce(n.text, s.value), n.start, n.end from NVTX_EVENTS n "
            "left join StringIds s on n.textId = s.id where coalesce(n.text, s.value) like 'wave6a.p%' "
            "and n.end is not null"
        ).fetchall()
        for label, start, stop in ranges:
            kernels = db.execute(
                "select s.value, k.start, k.end, k.blockX from CUPTI_ACTIVITY_KIND_KERNEL k "
                "join StringIds s on s.id = k.shortName where k.start >= ? and k.end <= ?",
                (start, stop),
            ).fetchall()
            copies = db.execute(
                "select start, end, streamId, bytes from CUPTI_ACTIVITY_KIND_MEMCPY "
                "where start >= ? and end <= ? and copyKind = 1", (start, stop),
            ).fetchall()
            kernel_ms = defaultdict(float)
            block_threads = defaultdict(set)
            busy = [(begin / 1000, end / 1000) for _, begin, end, _ in kernels]
            h2d = defaultdict(list)
            for name, begin, end, threads in kernels:
                kernel_ms[name] += (end - begin) / 1e6
                block_threads[name].add(threads)
            for begin, end, stream, nbytes in copies:
                h2d[stream].append((begin / 1000, end / 1000, nbytes))
            busy_ms = union_ms(busy)
            report[label] = {
                "kernel_ms": dict(kernel_ms),
                "block_threads": {name: sorted(counts) for name, counts in block_threads.items()},
                "h2d_by_stream": {
                    stream: {"calls": len(rows), "bytes": sum(row[2] for row in rows),
                             "h2d_ms": union_ms([row[:2] for row in rows]),
                             "exposed_h2d_ms": union_ms(busy + [row[:2] for row in rows]) - busy_ms}
                    for stream, rows in h2d.items()
                },
            }
    for run in range(2):
        for phase in ("prefill", "decode"):
            for count in (2048, 8192):
                marker = f"wave6a.p{count}.{run}.{phase}"
                if not report.get(marker, {}).get("kernel_ms"):
                    failures.append(f"{marker} CUDA activities missing")
        prefill = report.get(f"wave6a.p8192.{run}.prefill", {}).get("kernel_ms", {})
        for symbol, limit in (
            ("program_7", 18), ("program_21", 14), ("program_28", 6), ("down_stage_1", 55),
        ):
            elapsed = sum(ms for name, ms in prefill.items() if name.endswith(symbol))
            if not 0 < elapsed <= limit:
                failures.append(f"Packaged p8192 {symbol} timing run {run + 1}")
        decode = report.get(f"wave6a.p8192.{run}.decode", {}).get("kernel_ms", {})
        if not 0 < decode.get("flagmega_main_program_13", 0) <= 0.30:
            failures.append(f"Packaged small_t program_13 timing run {run + 1}")
    return report, failures


def check_acceptance(args):
    from flagmega.serving.speculative.dflash2_speculative import DFlash2SpeculativeSession

    verify_artifact(args.target_artifact)
    for role in ("commit", "commit_step", "draft"):
        verify_artifact(args.drafter / role)
    prompts = json.loads(args.prompts.read_text())
    prompts = {name: prompts[name] for name in ("conv", "prose", "struct", "p1024")}
    runtime = load(args.target_artifact, device=DEVICE, trust_verified=True)
    results, failures = {}, []
    try:
        state = runtime.create_state()
        logits, token = runtime.create_outputs()
        other = torch.empty_like(token)

        def plain(prompt):
            nonlocal token, other
            runtime.reset_state(state, preserve_graphs=True)
            runtime.prefill_into(logits, token, prompt, state, require_logits=True)
            if not torch.isfinite(logits).all():
                raise ValueError("Nonfinite plain prefill logits.")
            result = [runtime.read_next_token(token, state)]
            for _ in range(127):
                runtime.run_into(logits, other, token, state, require_logits=False)
                result.append(runtime.read_next_token(other, state))
                token, other = other, token
            return result

        reference = {name: plain(prompt) for name, prompt in prompts.items()}
        for n in (96, 48, 32):
            with patch.dict(os.environ, FLAGMEGA_DSPARK_DRAFT_VOCAB_SIZE=str(n * 1024),
                            FLAGMEGA_DSPARK_DRAFT_VOCAB_PATH=str(args.assets / f"draft_vocab_{n}k.pt")):
                session = DFlash2SpeculativeSession.load(runtime, args.drafter, max_context=4096)
            workloads = results[n] = {}
            for name, prompt in prompts.items():
                session.reset(state)
                session.generate(prompt, state, gen_len=32, warmup_windows=True)
                runs = workloads[name] = []
                for _ in range(2):
                    session.reset(state)
                    measured = session.generate(prompt, state, gen_len=128)
                    output = measured.pop("token_ids")
                    matched = sum(a == b for a, b in zip(output, reference[name], strict=True))
                    measured["tokens_matching_same_artifact_plain"] = matched
                    runs.append(measured)
                    if matched != 128:
                        failures.append(f"{n}K {name} differs from the same-artifact plain greedy decode")
            session.reset(state, preserve_graphs=False)
            del session
            gc.collect()
            torch.cuda.empty_cache()
    finally:
        runtime.close()
    eligible = []
    for n, workloads in results.items():
        ratios = []
        for name, rounds in workloads.items():
            base = results[96][name]
            accepted = sum(run["accepted_tokens"] for run in rounds) / max(1, sum(run["rounds"] for run in rounds))
            baseline = sum(run["accepted_tokens"] for run in base) / max(1, sum(run["rounds"] for run in base))
            ratios.append(accepted / baseline if baseline else 1.0)
        if min(ratios) >= 0.985:
            eligible.append(n)
    best = min(
        eligible, key=lambda n: sum(run["decode_ms"] for rounds in results[n].values() for run in rounds),
        default=None,
    )
    return {"widths": results, "fastest_with_98_5_percent_acceptance": best}, failures


def check_static():
    commands = {
        "lint": [sys.executable, "-m", "flagmega", "lint", "--json"],
        "ruff": ["ruff", "check", "src/flagmega"],
        "stubs": [sys.executable, "scripts/generate_op_stubs.py", "--check"],
        "docs_links": [sys.executable, "scripts/check_docs_links.py"],
    }
    report, failures = {}, []
    for gate, command in commands.items():
        proc = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
        report[gate] = {"command": command, "returncode": proc.returncode, "stdout": proc.stdout, "stderr": proc.stderr}
        if proc.returncode:
            failures.append(f"{gate} returned {proc.returncode}")
    return report, failures


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--target-artifact", type=Path, default=ASSETS / "artifacts/minicpm-o55-g006-wave6a-r4")
    parser.add_argument("--drafter", type=Path, default=ASSETS / "artifacts/dspark-drafter-nvfp4-fused")
    parser.add_argument("--assets", type=Path, default=ASSETS)
    parser.add_argument("--verified-target", type=Path, help="Reuse the exact artifact's CLI verification JSON.")
    parser.add_argument("--trace-nvtx", action="store_true", help="Label packaged intervals for Nsight Systems.")
    parser.add_argument("--trace-sqlite", type=Path, help="Audit an exported Nsight Systems SQLite trace.")
    parser.add_argument("--prompts", type=Path, help="MiniCPM short workload tokens for shortlist acceptance.")
    parser.add_argument("--long-prompts", type=Path, help="MiniCPM p8k benchmark token IDs.")
    parser.add_argument("--hidden-cases", type=Path, help="Trusted DSpark hidden-state fixture from previous runs.")
    parser.add_argument("--suite", choices=("projections", "moe", "head", "drafter", "packaged", "acceptance", "static", "nsys"),
                        action="append")
    args = parser.parse_args()
    report = {"target": "nvidia-sm120", "seed": 606, "failures": [],
              "timing": "two independent CUDA event averages per CUDA graph replay"}
    suites = args.suite or ["projections", "moe", "head", "drafter", "packaged", "acceptance", "static"]
    if "packaged" in suites and args.long_prompts is None:
        parser.error("--suite packaged requires --long-prompts")
    if "acceptance" in suites and args.prompts is None:
        parser.error("--suite acceptance requires --prompts")
    if "nsys" in suites and args.trace_sqlite is None:
        parser.error("--suite nsys requires --trace-sqlite")
    if any(suite not in ("static", "nsys") for suite in suites):
        if torch.cuda.get_device_capability(DEVICE) != (12, 0):
            parser.error("An NVIDIA SM120 GPU is required on cuda:0.")
        report.update({
            "gpu": torch.cuda.get_device_name(DEVICE), "torch": str(torch.__version__), "triton": triton.__version__,
            "flagtree": subprocess.check_output(
                ["git", "-C", str(Path(triton.__file__).resolve().parent), "rev-parse", "HEAD"], text=True,
            ).strip(),
            "gpu_driver_clock": subprocess.check_output(
                ["nvidia-smi", "--id=0", "--query-gpu=driver_version,clocks.max.sm,clocks.max.mem",
                 "--format=csv,noheader"], text=True,
            ).strip(),
        })
        torch.manual_seed(report["seed"])
    for suite in suites:
        print(f"Running {suite}", flush=True)
        try:
            results, failures = run_suite(suite, args)
            report[suite] = results
            report["failures"].extend(failures)
            print(json.dumps(results, default=str), flush=True)
        except Exception as exc:
            import traceback
            traceback.print_exc()
            report["failures"].append(f"{suite}: {type(exc).__name__}: {exc}")
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return bool(report["failures"])


def run_suite(suite, args):
    if suite == "projections":
        return check_projections()
    if suite == "moe":
        return check_moe()
    if suite == "head":
        return check_heads(args)
    if suite == "drafter":
        return check_drafter(args.drafter)
    if suite == "static":
        return check_static()
    if suite == "packaged":
        return check_packaged(args)
    if suite == "acceptance":
        return check_acceptance(args)
    if suite == "nsys":
        return check_nsys_trace(args.trace_sqlite)
    raise ValueError(f"Unknown suite: {suite}")


if __name__ == "__main__":
    sys.exit(main())
