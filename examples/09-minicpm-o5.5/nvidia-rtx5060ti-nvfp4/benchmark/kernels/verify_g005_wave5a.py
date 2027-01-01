#!/usr/bin/env python3
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Verify SM120 NVFP4 projection parity, schedule resources and DSpark replay."""

import argparse
import json
import subprocess
import sys
from functools import partial
from pathlib import Path

import torch
import triton
import triton.language as tl
from verify_g004_wave4a import DEVICE, resources, schedule, spill_free, time_twice, verify_drafter

from flagmega.compiler.ops.matmul.codegen.triton.kernels.platforms.nvidia.sm120.nvfp4 import (
    nvfp4_dot_scaled_matmul,
)
from flagmega.ir.formats.weight_storage import swizzle_block_scale

SHAPES = {
    "linear_input": (12352, 2048, (8192, 12288, 12320, 12352), False, False),
    "linear_output": (2048, 4096, (), True, False),
    "attention_input": (9216, 2048, (4096, 4608, 5120, 9216), False, True),
    "attention_output": (2048, 4096, (), True, False),
    "shared_input": (1024, 2048, (), False, False),
    "shared_output": (2048, 512, (), False, False),
}
PREFILL_TILES = [(64, 128, 1), (128, 256, 2), (128, 256, 3), (128, 128, 2), (128, 128, 3)]


def run_projection(tokens, shape, tiles, *, repeats, layers=1):
    n, k, ends, has_residual, has_column_scale = shape
    bm, bn, bk, stages, group_m = tiles
    device = DEVICE
    codes_a = torch.randint(256, (tokens, k // 2), device=device, dtype=torch.uint8)
    weights = tuple(
        (torch.randint(256, (n, k // 2), device=device, dtype=torch.uint8),
         torch.randint(40, 65, (n, k // 16), device=device, dtype=torch.uint8))
        for _ in range(layers)
    )
    scales_a = torch.randint(40, 65, (tokens, k // 16), device=device, dtype=torch.uint8)
    swizzled = tuple((codes, swizzle_block_scale(scales, n, k // 16).contiguous()) for codes, scales in weights)
    dtype = torch.float32 if has_column_scale else torch.bfloat16
    ref = torch.empty((tokens, n), dtype=dtype, device=device)
    out = torch.empty((tokens, n), dtype=torch.bfloat16, device=device) if not ends else None
    widths = tuple(hi - lo for lo, hi in zip((0, *ends[:-1]), ends, strict=True)) if ends else ()
    outputs = tuple(torch.empty((tokens, w), dtype=torch.bfloat16, device=device) for w in widths)
    residual = torch.randn_like(out) if has_residual else None
    col_scale = torch.randn(n, device=device) if has_column_scale else None
    grid = (triton.cdiv(tokens, bm) * triton.cdiv(n, bn),)
    wm, wn = 1, 1
    m_reps, n_reps = bm // 16, bn // 8
    while wm * wn < 4:
        if n_reps > m_reps:
            wn *= 2
            n_reps //= 2
        else:
            wm *= 2
            m_reps //= 2

    def launch(weight, dest, *, swizzle, out_type, epilogue):
        codes, scales = weight
        return nvfp4_dot_scaled_matmul[grid](
            codes_a, scales_a, codes, scales, dest, tokens, 0.0625,
            n, k, bm, bn, bk, wm, wn, stages, group_m, swizzle, False, n % bn == 0,
            n, out_type, SINGLE_M=tokens <= bm, num_warps=4, num_stages=stages, **epilogue,
        )

    baseline = partial(launch, dest=ref, swizzle=False, out_type=tl.float32 if has_column_scale else tl.bfloat16,
                       epilogue={})
    fused = partial(launch, dest=out if out is not None else outputs[0], swizzle=True, out_type=tl.bfloat16,
                    epilogue={"Residual": residual, "residual_stride": n if has_residual else 0,
                              "HAS_RESIDUAL": has_residual, "ColumnScale": col_scale, "SplitOutputs": outputs or None,
                              "SPLIT_STRIDES": widths or None, "SPLIT_ENDS": ends or None})

    def replay(launch, packed_weights):
        for weight in packed_weights:
            launch(weight)

    baseline_usage = resources(baseline(weights[0]))
    usage = resources(fused(swizzled[0]))
    difference = 0.0
    for row_major, packed in zip(weights, swizzled, strict=True):
        baseline(row_major)
        fused(packed)
        expected = (ref * col_scale).bfloat16() if has_column_scale else ref
        if has_residual:
            expected = (expected.float() + residual.float()).bfloat16()
        reference_parts = expected.split(widths, dim=1) if ends else (expected,)
        actual_parts = outputs if ends else (out,)
        difference = max(difference, *(float((actual.float() - ref_part.float()).abs().max())
                                       for actual, ref_part in zip(actual_parts, reference_parts, strict=True)))
    if difference != 0:
        raise RuntimeError(f"Projection parity failed for {(tokens, n, k, tiles)} with max_abs_diff {difference}")
    return {"tile": tiles, "layers": layers, "max_abs_diff": difference, "resources": usage,
            "baseline_resources": baseline_usage,
            "ms": time_twice(partial(replay, fused, swizzled), repeats=repeats),
            "baseline_gemm_ms": time_twice(partial(replay, baseline, weights), repeats=repeats)}


def nvfp4_calls(manifest):
    calls = manifest["codegen"]["runtime_binding"]["call_abi"]["kernel_calls"]
    return {call["call"]: call["parameters"] for call in calls
            if call.get("variant") == "sm120_nvfp4_mma_w4a4"}


def verify_minicpm(artifact):
    subprocess.run([sys.executable, "-m", "flagmega", "artifact", "verify", str(artifact), "--json"],
                   check=True, stdout=sys.stderr)
    root = json.loads((artifact / "artifact.json").read_text())
    if root["codegen_backend"] != "triton" or any(artifact.rglob("*.cu")):
        raise RuntimeError("Expected a Triton MiniCPM artifact")
    output = subprocess.check_output(
        [sys.executable, "-m", "flagmega", "analyze", "--artifact", str(artifact),
         "--skip-rdata-verify", "--json"], text=True,
    )
    analysis = json.loads(output)["analysis"]
    report = {
        "artifact": str(artifact),
        "analysis_bucket": root["anchor_bucket_id"],
        "warnings": [finding for finding in analysis["findings"] if finding["severity"] == "warning"],
        "buckets": {},
    }
    for bucket in root["buckets"]:
        if bucket["id"] not in ("small_t", "prefill"):
            continue
        ir = artifact / bucket["ir_path"]
        calls = []
        for function in ("linear_attention", "full_attention", "moe"):
            output = subprocess.check_output(
                [sys.executable, "-m", "flagmega", "schedule", str(ir), "--function", function, "--json"], text=True,
            )
            calls.extend(json.loads(output)["runtime_binding"]["call_abi"]["kernel_calls"])
        report["buckets"][bucket["id"]] = {
            "semantic_hash": bucket["semantic_hash"],
            "projections": {call["call"]: call["parameters"] for call in calls
                            if call.get("variant") == "sm120_nvfp4_mma_w4a4"},
            "norm_and_quantize_launches": {
                call["call"]: call["family"] for call in calls
                if "norm" in call["call"] and call["family"] in ("rms_norm", "norm_router", "quantize_nvfp4")
            },
        }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--drafter", type=Path)
    parser.add_argument("--minicpm", type=Path)
    parser.add_argument("--suite", choices=("sweep", "projections", "prefill_stack", "drafter", "minicpm"),
                        action="append", required=True)
    args = parser.parse_args()
    if "drafter" in args.suite and args.drafter is None:
        parser.error("--suite drafter requires --drafter")
    if "minicpm" in args.suite and args.minicpm is None:
        parser.error("--suite minicpm requires --minicpm")
    report = {"target": "nvidia-sm120"}
    if any(suite != "minicpm" for suite in args.suite):
        if torch.cuda.get_device_capability(DEVICE) != (12, 0):
            parser.error("An SM120 GPU must be visible as cuda:0")
        properties = torch.cuda.get_device_properties(DEVICE)
        flagtree = subprocess.check_output(
            ["git", "-C", str(Path(triton.__file__).resolve().parent), "rev-parse", "HEAD"], text=True,
        ).strip()
        torch.manual_seed(505)
        driver = subprocess.check_output(
            ["nvidia-smi", "--id=0", "--query-gpu=driver_version", "--format=csv,noheader"], text=True,
        ).strip()
        report = {"gpu": properties.name, "driver": driver, "flagtree": flagtree, "torch": str(torch.__version__),
                  "target": "nvidia-sm120", "seed": 505, "timing": "CUDA events per CUDA graph replay"}
    failures = []

    def save():
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")

    if "sweep" in args.suite:
        sweep = report["sweep"] = {}
        for name in ("linear_input", "attention_input", "linear_output"):
            measurements = sweep[name] = []
            for bm, bn, stages in PREFILL_TILES:
                try:
                    measurement = run_projection(8192, SHAPES[name], (bm, bn, 128, stages, 8), repeats=20)
                except triton.OutOfResources as exc:
                    measurement = {"tile": (bm, bn, 128, stages, 8), "error": str(exc)}
                measurements.append(measurement)
                save()
    if "projections" in args.suite:
        rules = schedule("sm120_nvfp4_mma_w4a4")
        projections = report["projections"] = {}
        for name, shape in SHAPES.items():
            results = projections[name] = {}
            for tokens in (1, 4, 8, 16, 8192):
                rule = next(rule for rule in rules if rule["m_range"][0] <= tokens <= rule["m_range"][1]
                            and rule.get("n_range", (1, float("inf")))[0] <= shape[0]
                            <= rule.get("n_range", (1, float("inf")))[1]
                            and rule.get("k_range", (1, float("inf")))[0] <= shape[1]
                            <= rule.get("k_range", (1, float("inf")))[1])
                tile = (*(rule[key] for key in ("tile_m", "tile_n", "tile_k", "num_stages")),
                        rule.get("extra_params", {}).get("group_m", 1 if tokens <= 16 else 8))
                result = results[tokens] = run_projection(tokens, shape, tile, repeats=80 if tokens <= 16 else 20)
                usage = result["resources"]
                if not spill_free(usage) or (tokens <= 16 and usage["REG"] > 96):
                    failures.append(f"{name} T={tokens} failed the register or spill gate")
                save()
    if "prefill_stack" in args.suite:
        rule = next(rule for rule in schedule("sm120_nvfp4_mma_w4a4")
                    if rule.get("n_range") == [12352, 12352] and rule["m_range"][0] <= 8192 <= rule["m_range"][1])
        tile = (*(rule[key] for key in ("tile_m", "tile_n", "tile_k", "num_stages")),
                rule["extra_params"]["group_m"])
        stack = report["prefill_stack"] = run_projection(8192, SHAPES["linear_input"], tile, repeats=8, layers=30)
        if not spill_free(stack["resources"]) or max(stack["ms"]) > 65:
            failures.append("30 p8k linear input projections exceeded the latency or spill gate")
        save()
    if "drafter" in args.suite:
        draft = report["drafter"] = verify_drafter(args.drafter)
        if max(draft["gpu_ms"]) > 0.80:
            failures.append("DSpark draft exceeded 0.80 ms")
        if any(usage["spill_load"] or usage["spill_store"] or usage["LOCAL"] for usage in draft["resources"].values()):
            failures.append("DSpark draft spilled registers")
        manifest = json.loads((Path(draft["artifact"]) / "artifact.json").read_text())
        calls = nvfp4_calls(manifest)
        draft["nvfp4"] = {
            name: {"swizzled_scales": calls[name]["swizzled_scales"],
                   "resources": draft["resources"][program["symbol"]]}
            for program in manifest["codegen"]["kernels"] for name in program["calls"] if name in calls
        }
        if len(draft["nvfp4"]) != 4 * manifest["metadata"]["num_layers"] or any(
            not item["swizzled_scales"] or item["resources"]["REG"] > 96 for item in draft["nvfp4"].values()
        ):
            failures.append("DSpark draft failed the NVFP4 layout or register gate")
        save()
    if "minicpm" in args.suite:
        minicpm = report["minicpm"] = verify_minicpm(args.minicpm)
        warnings = minicpm["warnings"]
        names = [call["name"] for finding in warnings for call in finding["evidence"]["calls"]]
        if len(warnings) != 1 or names != ["dflash_taps"]:
            failures.append("MiniCPM artifact expected only the dflash_taps warning")
        for bucket, result in minicpm["buckets"].items():
            if len(result["projections"]) != 6 or any(
                not params["swizzled_scales"] for params in result["projections"].values()
            ):
                failures.append(f"{bucket} failed the NVFP4 layout gate")
        save()
    report["failures"] = failures
    save()
    if failures:
        raise SystemExit("\n".join(failures))


if __name__ == "__main__":
    main()
