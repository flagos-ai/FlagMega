#!/usr/bin/env python3
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Audit Wave 4A SM120 MoE and projection kernels and time CUDA graph replays."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import torch
import triton
import triton.language as tl

from flagmega.compiler.ops.matmul.codegen.triton.kernels.platforms.nvidia.sm120 import nvfp4
from flagmega.compiler.ops.moe.codegen.triton.kernels.platforms.nvidia.sm120 import nvfp4_moe_compact as compact
from flagmega.compiler.ops.moe.codegen.triton.kernels.platforms.nvidia.sm120 import nvfp4_moe_prefill as prefill
from flagmega.runtime import load
from flagmega.serving.speculative.drafter_config import CompiledDrafterConfig

DEVICE = "cuda:0"
DEPTH, TOP_K, HIDDEN, INTER = 40, 8, 2048, 512
SLAB = triton.cdiv(INTER * (HIDDEN // 2 + HIDDEN // 16) + 4, 128) * 128
SLOT_BYTES = triton.cdiv(3 * SLAB, 4096) * 4096


def schedule(variant):
    output = subprocess.check_output(
        [sys.executable, "-m", "flagmega", "query", "schedule", "--target", "nvidia-sm120",
         "--variant", variant, "--json"], text=True,
    )
    return json.loads(output)["result"]["rules"]


def resources(kernel):
    with TemporaryDirectory() as directory:
        path = Path(directory) / "kernel.cubin"
        path.write_bytes(kernel.asm["cubin"])
        dump = subprocess.check_output(["cuobjdump", "-res-usage", str(path)], text=True)
    return {
        **{name: int(re.search(rf"\b{name}:(\d+)", dump)[1]) for name in ("REG", "STACK", "LOCAL")},
        "shared_bytes": kernel.metadata.shared,
        "spill_load": kernel.metadata.ptxas_spill_load_bytes,
        "spill_store": kernel.metadata.ptxas_spill_store_bytes,
    }


def spill_free(usage):
    return all(usage[field] == 0 for field in ("STACK", "LOCAL", "spill_load", "spill_store"))


def time_twice(run, *, repeats):
    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream(device=DEVICE)
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run()
    with torch.cuda.graph(graph, stream=stream):
        run()
    with torch.cuda.stream(stream):
        graph.replay()
        times = []
        for _ in range(2):
            start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(repeats):
                graph.replay()
            stop.record()
            stop.synchronize()
            times.append(start.elapsed_time(stop) / repeats)
    return times


def buffer(*shape, dtype=torch.uint8):
    return torch.empty(shape, dtype=dtype, device=DEVICE)


def bank(layers, experts):
    weights = torch.randint(256, (layers, experts, SLOT_BYTES), dtype=torch.uint8, device=DEVICE)
    for offset, n, k in ((0, INTER, HIDDEN), (SLAB, INTER, HIDDEN), (2 * SLAB, HIDDEN, INTER)):
        end = offset + n * (k // 2 + k // 16)
        weights[..., offset + n * (k // 2):end] = 56
        weights[..., end:end + 4].view(torch.float32).fill_(1 / k)
    return weights


def verify_compact(sm_count):
    experts = 32
    weights = bank(DEPTH, experts)
    ids = ((torch.arange(16, device=DEVICE)[:, None] * 5 + torch.arange(TOP_K, device=DEVICE))
           % experts).to(torch.int32)
    slots = ids.to(torch.int64) * SLOT_BYTES
    # Exercise both tiers through the clock cache's cold-in-resident slot tag.
    mixed_slots = slots | ((ids % 3 == 0).to(torch.int64) << 62)
    x = torch.randn((16, HIDDEN), device=DEVICE, dtype=torch.bfloat16)
    scores = torch.rand((16, TOP_K), device=DEVICE)
    output = buffer(16, HIDDEN, dtype=torch.bfloat16)
    offsets = buffer(385, dtype=torch.int32)
    sorted_tok, sorted_route = (buffer(16 * TOP_K, dtype=torch.int32) for _ in range(2))
    bases = buffer(16 * TOP_K, dtype=torch.int64)
    count = buffer(2, dtype=torch.int32)
    a_codes, a_scales = buffer(16, HIDDEN // 2), buffer(16, HIDDEN // 16)
    a_globals = buffer(16, dtype=torch.float32)
    act_codes, act_scales = buffer(16 * TOP_K, INTER // 2), buffer(16 * TOP_K, INTER // 16)
    parts = buffer(16, TOP_K, HIDDEN, dtype=torch.bfloat16)
    old_act = buffer(16 * TOP_K, INTER, dtype=torch.bfloat16)
    old_globals = buffer(16 * TOP_K, dtype=torch.float32)
    gate, down = sorted(schedule("sm120_compact_m8"), key=lambda rule: bool(rule.get("fusion_role")))

    def launch(layer, width, bn, *, legacy=False, mixed=False):
        weights_layer = weights[layer]
        pointers = (x, ids, scores, weights_layer, mixed_slots if mixed else slots, weights_layer, weights_layer,
                    output, offsets, sorted_tok, sorted_route, bases, count, a_codes, a_scales, a_globals,
                    old_act if legacy else None, act_codes, act_scales, old_globals if legacy else None, parts)
        gate_grid = (4 * sm_count,)
        down_grid = ((6 if legacy else down["extra_params"]["ctas_per_sm"]) * sm_count,)
        phases = [(0, (5 if legacy else 17,), 4, 1, None), (2, gate_grid, 4, gate["num_stages"], gate["maxnreg"])]
        if legacy:
            phases.append((3, (8,), 4, 1, None))
        phases.extend([(4, down_grid, 2 if legacy else 4, down["num_stages"], down["maxnreg"]),
                       (5, gate_grid, 4, gate["num_stages"], gate["maxnreg"])])
        if legacy:
            phases.append((6, (8,), 4, 1, None))
        phases.extend([(7, down_grid, 2 if legacy else 4, down["num_stages"], down["maxnreg"]),
                       (8, (64,), 4, 1, None)])
        return {
            phase: compact.dispatch_compact_moe_phase[grid](
                *pointers, width, HIDDEN, HIDDEN, 0, SLAB, 2 * SLAB, SLOT_BYTES, TOP_K, INTER, HIDDEN,
                gate["tile_m"], gate["tile_n"], gate["tile_k"], gate["num_stages"], tl.bfloat16, phase,
                PDL=True, DOWN_WARPS=2 if legacy else 4, DOWN_BM=down["tile_m"], DOWN_BN=bn,
                DOWN_BK=down["tile_k"], DOWN_STAGES=down["num_stages"], QUANT_ROWS=16,
                ACT_PRE_SCALE=0.0 if legacy else 16.0, num_warps=warps, num_stages=stages, maxnreg=cap,
                launch_pdl=True,
            )
            for phase, grid, warps, stages, cap in phases
        }

    def all_layers(width, bn, *, legacy=False):
        for layer in range(DEPTH):
            launch(layer, width, bn, legacy=legacy)

    report = {"active_experts": {width: int(ids[:width].unique().numel()) for width in (1, 4, 6, 8)}}
    launch(0, 16, 32, legacy=True)
    old_result = output.clone()
    for bn in (64, 128):
        kernels = launch(0, 16, bn)
        reference = output.clone()
        error = float(torch.linalg.vector_norm(reference.float() - old_result.float())
                      / torch.linalg.vector_norm(old_result.float()))
        if not torch.isfinite(reference).all() or error > 0.1:
            raise RuntimeError(f"Compact MoE BN={bn} relative L2 {error}")
        for mixed in (False, True):
            for width in range(1, 17):
                launch(0, width, bn, mixed=mixed)
                if not torch.equal(output[:width].view(torch.int16), reference[:width].view(torch.int16)):
                    raise RuntimeError(f"Compact MoE BF16 bits changed at BN={bn}, T={width}, mixed={mixed}")
        audit = {phase: resources(kernels[phase]) for phase in kernels}
        report[bn] = {
            "resources": audit,
            "width_range_bit_exact": [1, 16],
            "mixed_tiers_bit_exact": True,
            "relative_l2_vs_legacy": error,
            "milliseconds": {
                width: time_twice(partial(all_layers, width, bn), repeats=16) for width in (1, 4, 6, 8)
            },
        }
    report["legacy_milliseconds"] = {
        width: time_twice(partial(all_layers, width, 32, legacy=True), repeats=16) for width in (1, 4, 6, 8)
    }
    return report


def verify_prefill(sm_count, maxnreg):
    tokens, experts = 8192, 256
    sorted_count = tokens * TOP_K
    rows_per_expert = sorted_count // experts
    weights, = bank(1, experts)
    slots = torch.arange(experts, device=DEVICE, dtype=torch.int64) * SLOT_BYTES
    offsets = torch.arange(experts + 1, device=DEVICE, dtype=torch.int32) * rows_per_expert
    source = torch.arange(tokens, device=DEVICE, dtype=torch.int32).repeat(TOP_K)
    routes = torch.arange(TOP_K, device=DEVICE, dtype=torch.int32).repeat_interleave(tokens)
    codes = torch.randint(256, (tokens, HIDDEN // 2), device=DEVICE, dtype=torch.uint8)
    scales = torch.full((tokens, HIDDEN // 16), 56, device=DEVICE, dtype=torch.uint8)
    globals_ = torch.full((tokens,), 1 / 16, device=DEVICE)
    act = buffer(sorted_count, INTER, dtype=torch.bfloat16)
    gate, down = sorted(schedule("sm120_prefill_w4a4"), key=lambda rule: bool(rule.get("fusion_role")))

    def launch(stages, *, legacy=False):
        bm, bn, bk = (64, 32, 256) if legacy else (gate["tile_m"], gate["tile_n"], gate["tile_k"])
        grid = (4 * sm_count,) if legacy else (
            (triton.cdiv(16384 * TOP_K, bm) + experts - 1) * triton.cdiv(INTER, bn),
        )
        return prefill.grouped_gate_up_swiglu_bf16[grid](
            weights, weights, slots, offsets, source, codes, scales, globals_, act,
            0, SLAB, experts, INTER, HIDDEN, bm, bn, bk, stages,
            STAGE_MODE=1, TaskOffsets=task_offsets, DIRECT_RESIDENT_GRID=not legacy,
            num_warps=gate["num_warps"], num_stages=stages,
            maxnreg=176 if legacy else maxnreg or gate["maxnreg"],
        )

    task_offsets = (torch.arange(experts + 1, device=DEVICE, dtype=torch.int32)
                    * triton.cdiv(rows_per_expert, gate["tile_m"]))
    baseline = launch(2, legacy=True)
    reference = act.clone()

    def layers(stages, *, legacy=False):
        for _ in range(DEPTH):
            launch(stages, legacy=legacy)

    report = {
        "maxnreg": maxnreg or gate["maxnreg"],
        "legacy": {"resources": resources(baseline),
                   "gate_up_stage_1_ms": time_twice(partial(layers, 2, legacy=True), repeats=4)},
    }

    for stages in (2, 3):
        kernel = launch(stages)
        error = float(torch.linalg.vector_norm(act.float() - reference.float())
                      / torch.linalg.vector_norm(reference.float()))
        if not torch.isfinite(act).all() or error > 0.005:
            raise RuntimeError(f"Prefill gate-up stages={stages} relative L2 {error}")
        usage = resources(kernel)

        report[stages] = {"relative_l2_vs_legacy": error, "resources": usage,
                          "gate_up_stage_1_ms": time_twice(partial(layers, stages), repeats=4)}

    stage_map = torch.cat((torch.zeros_like(offsets[:-1]), torch.arange(experts, device=DEVICE, dtype=torch.int32)))
    bm, bn, bk = (gate["tile_m"], gate["tile_n"], gate["tile_k"])
    for mode in (0, 2):
        kernel = prefill.grouped_gate_up_swiglu_bf16[(triton.cdiv(INTER, bn), experts)](
            weights, weights, slots, offsets, source, codes, scales, globals_, act,
            0, SLAB, experts, INTER, HIDDEN, bm, bn, bk, gate["num_stages"],
            STAGE_MODE=mode, StageMap=stage_map if mode == 2 else None,
            StageWeights=weights if mode == 2 else None, STAGE_SLOT_BYTES=SLOT_BYTES,
            num_warps=gate["num_warps"], num_stages=gate["num_stages"], maxnreg=maxnreg or gate["maxnreg"],
        )
        torch.testing.assert_close(act, reference, atol=0, rtol=0)
        report[f"gate_up_stage_{mode}"] = resources(kernel)

    act_codes = torch.randint(256, (sorted_count, INTER // 2), device=DEVICE, dtype=torch.uint8)
    act_scales = torch.full((sorted_count, INTER // 16), 56, device=DEVICE, dtype=torch.uint8)
    act_globals = torch.full((sorted_count,), 1 / 16, device=DEVICE)
    scores = torch.full((tokens, TOP_K), 1 / TOP_K, device=DEVICE)
    accum = torch.zeros((tokens, HIDDEN), device=DEVICE, dtype=torch.int32)
    tasks = torch.cat((task_offsets, offsets.new_tensor([experts]), offsets[:-1] // rows_per_expert))
    down_kernel = prefill.grouped_down_fp4[(4 * sm_count,)](
        weights, weights, slots, offsets, source, routes, scores, act_codes, act_scales, act_globals, accum,
        2 * SLAB, experts, TOP_K, HIDDEN, INTER,
        down["tile_m"], down["tile_n"], down["tile_k"], down["num_stages"], STAGE_MODE=1, TaskOffsets=tasks,
        num_warps=down["num_warps"], num_stages=down["num_stages"], maxnreg=down["maxnreg"],
    )
    report["down_stage_1"] = resources(down_kernel)
    return report


def verify_projections():
    width, rows, groups_per_tile = 6144, 16, 64
    source = torch.full((rows, 2 * width), 0.5, dtype=torch.bfloat16, device=DEVICE)
    act = ((source[:, :width].float() * source[:, :width].float().sigmoid()).bfloat16()
           * source[:, width:]).contiguous()
    codes, scales, globals_ = buffer(rows, width // 2), buffer(rows, width // 16), buffer(1, dtype=torch.float32)
    ref_codes, ref_scales = torch.empty_like(codes), torch.empty_like(scales)
    partials = buffer(32, dtype=torch.float32)
    group_count = rows * width // 16
    grid = (triton.cdiv(group_count, groups_per_tile),)
    nvfp4.nvfp4_amax_partials[(32,)](act, partials, rows * width, 32, 256)
    glu = nvfp4.nvfp4_quantize_activation[grid](
        source, partials, codes, scales, globals_, group_count, 32, groups_per_tile, 4,
        True, True, True, width, 0, width // 2, num_warps=4,
    )
    nvfp4.nvfp4_quantize_activation[grid](
        act, partials, ref_codes, ref_scales, globals_, group_count, 32, groups_per_tile, 4,
        True, True, num_warps=4,
    )
    if not torch.equal(codes, ref_codes) or not torch.equal(scales, ref_scales):
        raise RuntimeError("Unmasked SwiGLU quantization changed packed bits")
    rule = next(rule for rule in schedule("sm120_nvfp4_mma_w4a4") if rule.get("m_range") == [1, 16])
    bm, bn, bk = (rule[k] for k in ("tile_m", "tile_n", "tile_k"))
    report = {"unmasked_swiglu": resources(glu)}

    def launch(a, sa, b, sb, out, n, k, tokens):
        return nvfp4.nvfp4_dot_scaled_matmul[(triton.cdiv(n, bn),)](
            a, sa, b, sb, out, tokens, 1.0, n, k, bm, bn, bk, 1, 4, rule["num_stages"],
            1, True, tokens == bm, n % bn == 0, n, tl.bfloat16,
            num_warps=rule["num_warps"], num_stages=rule["num_stages"],
        )

    for n, k in ((1024, 2048), (2048, 6144), (6144, 2048), (9216, 2048), (12288, 2048), (12352, 2048)):
        a = torch.full((rows, k // 2), 0x22, device=DEVICE, dtype=torch.uint8)
        b = torch.full((n, k // 2), 0x22, device=DEVICE, dtype=torch.uint8)
        sa = torch.full((rows, k // 16), 56, device=DEVICE, dtype=torch.uint8)
        sb = torch.full((triton.cdiv(n, 128), k // 64, 512), 56, device=DEVICE, dtype=torch.uint8)
        out = buffer(rows, n, dtype=torch.bfloat16)

        measurements = {}
        for tokens in (1, 16):
            run = partial(launch, a, sa, b, sb, out, n, k, tokens)
            kernel = run()
            if not torch.all(out[:tokens] == k):
                raise RuntimeError(f"W4A4 projection disagrees with the exact dot at {(tokens, n, k)}")
            usage = resources(kernel)
            measurements[tokens] = {"resources": usage,
                                    "ms": time_twice(run, repeats=100) if spill_free(usage) else []}
        report[f"{n}x{k}"] = measurements
    return report


def verify_drafter(artifact):
    draft = artifact / "draft"
    subprocess.run([sys.executable, "-m", "flagmega", "artifact", "verify", str(draft), "--json"],
                   check=True, stdout=sys.stderr)
    manifest = json.loads((draft / "artifact.json").read_text())
    if manifest["codegen_backend"] != "triton" or any(draft.rglob("*.cu")):
        raise RuntimeError("Expected a Triton DSpark draft")
    config = CompiledDrafterConfig.from_source(manifest["metadata"]["dflash2_config"])
    runtime = load(draft, device=DEVICE, trust_verified=True)
    try:
        context = min(config.sliding_window, 128)
        embeds = torch.randn((config.block_size, config.hidden_size), device=DEVICE, dtype=torch.bfloat16)
        positions = torch.arange(context, context + config.block_size, device=DEVICE, dtype=torch.int32)
        bounds = torch.tensor([0, context], device=DEVICE, dtype=torch.int32)
        kv = torch.randn(
            (2 * config.num_hidden_layers, config.sliding_window, config.num_key_value_heads, config.head_dim),
            device=DEVICE, dtype=torch.bfloat16,
        )
        args = (embeds, positions, bounds, *kv.unbind(0))
        output = buffer(config.draft_tokens, config.hidden_size, dtype=torch.bfloat16)
        runtime.prepare(*args, output=output)
        run = partial(runtime.run_into, output, *args)
        run()
        if not torch.isfinite(output).all():
            raise RuntimeError("DSpark draft returned nonfinite hidden rows")
        audit = {
            spec["symbol"]: resources(kernel.compiled_kernel)
            for spec, kernel in zip(runtime.codegen["kernels"], runtime._prepared, strict=True)
        }
        gpu_ms = time_twice(run, repeats=40)
        for _ in range(3):
            run()
        wall = []
        for _ in range(2):
            torch.cuda.synchronize()
            start = perf_counter()
            for _ in range(40):
                run()
            torch.cuda.synchronize()
            wall.append(1000 * (perf_counter() - start) / 40)
        return {"artifact": str(draft), "prefix_tokens": context, "resources": audit,
                "gpu_ms": gpu_ms, "wall_ms": wall}
    finally:
        runtime.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--suite", choices=("compact", "prefill", "projections", "drafter"), action="append")
    parser.add_argument("--drafter", type=Path)
    parser.add_argument("--prefill-maxnreg", type=int, help="Override the register cap for a prefill sweep")
    args = parser.parse_args()
    if torch.cuda.get_device_capability(DEVICE) != (12, 0):
        parser.error("The audit requires an SM120 GPU")
    torch.manual_seed(420)
    gpu = torch.cuda.get_device_properties(DEVICE)
    flagtree = subprocess.check_output(
        ["git", "-C", str(Path(triton.__file__).resolve().parent), "rev-parse", "HEAD"], text=True,
    ).strip()
    report = {"gpu": gpu.name, "flagtree": flagtree, "torch": str(torch.__version__),
              "target": "nvidia-sm120", "seed": 420}
    suites = {"compact": partial(verify_compact, gpu.multi_processor_count),
              "prefill": partial(verify_prefill, gpu.multi_processor_count, args.prefill_maxnreg),
              "projections": verify_projections}
    if args.drafter is not None:
        suites["drafter"] = partial(verify_drafter, args.drafter)
    if args.suite and "drafter" in args.suite and args.drafter is None:
        parser.error("--suite drafter requires --drafter")
    for name in args.suite or suites:
        report[name] = suites[name]()
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print(f"Completed {name}", flush=True)
    failures = []
    if "compact" in report:
        _, down = sorted(schedule("sm120_compact_m8"), key=lambda rule: bool(rule.get("fusion_role")))
        selected = report["compact"][down["tile_n"]]
        if not all(map(spill_free, selected["resources"].values())) or max(selected["milliseconds"][1]) > 2.0:
            failures.append("compact MoE failed the spill or T=1 latency gate")
    if "prefill" in report:
        gate = next(rule for rule in schedule("sm120_prefill_w4a4") if not rule.get("fusion_role"))
        selected = report["prefill"][gate["num_stages"]]
        if (max(selected["gate_up_stage_1_ms"]) > 100.0 or not spill_free(selected["resources"])
                or not all(spill_free(report["prefill"][name]) for name in
                           ("gate_up_stage_0", "gate_up_stage_2", "down_stage_1"))):
            failures.append("prefill MoE failed the spill or p8k latency gate")
    if "projections" in report:
        projection = report["projections"]
        if not spill_free(projection["unmasked_swiglu"]) or any(
            not run["ms"] for name, widths in projection.items() if name != "unmasked_swiglu"
            for run in widths.values()
        ):
            failures.append("NVFP4 projections failed the spill gate")
    if "drafter" in report:
        selected = report["drafter"]
        if max(selected["gpu_ms"]) > 0.85 or not all(map(spill_free, selected["resources"].values())):
            failures.append("DSpark draft failed the spill or 0.85 ms latency gate")
    if failures:
        raise SystemExit("\n".join(failures))


if __name__ == "__main__":
    main()
