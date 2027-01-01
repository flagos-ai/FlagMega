# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Check the Wave 3B kernels on an RTX 5060 Ti with the worktree on PYTHONPATH."""

from __future__ import annotations

import argparse
import json
import subprocess
from functools import partial
from pathlib import Path

import torch
import triton
import triton.testing
from triton import language as tl
from verify_g002_wave2b import (
    DEVICE,
    DIM,
    GROUP,
    KV_HEADS,
    LAYERS,
    LOG2_SCALE,
    PAGE,
    Q_HEADS,
    STRIDES,
    PackedDecode,
    _launch_prefill,
    _read_fp8,
    compile_options,
    fp32_error,
    git_revision,
    make_cache,
    resource_use,
    rules,
    spill_free,
)

from flagmega.compiler.ops.attention.codegen.triton.kernels.platforms.nvidia.sm120.flash_paged_fp8 import (
    flash_paged_fp8_sm120,
)
from flagmega.compiler.ops.attention.codegen.triton.kernels.platforms.nvidia.sm120.gqa_decode_fp8 import (
    gqa_decode_fp8_reduce,
)
from flagmega.compiler.ops.moe.codegen.triton.kernels.platforms.nvidia.sm120 import nvfp4_moe_compact as moe
from flagmega.compiler.ops.recurrent.codegen.triton.kernels.platforms.nvidia.sm120 import gdn_chunked_wy as gdn


def record_resources(kernels):
    resources = {name: resource_use(kernel) for name, kernel in kernels.items()}
    bad = {name: usage for name, usage in resources.items() if not spill_free(usage)}
    if bad:
        raise RuntimeError(f"SM120 resource gate failed: {bad}")
    return resources


def time_twice(fn):
    return [triton.testing.do_bench_cudagraph(fn, rep=45) for _ in range(2)]


@triton.jit
def _sigmoid_reference(gate, result, SIZE: tl.constexpr):
    i = tl.program_id(0) * 256 + tl.arange(0, 256)
    x = tl.load(gate + i, i < SIZE, 0).to(tl.float32)
    tl.store(result + i, tl.sigmoid(x), i < SIZE)


def assert_gate(gate, plain, actual):
    rounded_sigmoid = torch.empty_like(gate)
    _sigmoid_reference[(triton.cdiv(gate.numel(), 256),)](gate, rounded_sigmoid, gate.numel())
    reference = plain * rounded_sigmoid
    assert torch.equal(reference.view(torch.int16), actual.view(torch.int16)), "Gate changed BF16 output bits"


def verify_flash():
    length = 8192
    q = torch.randn((length, Q_HEADS, DIM), device=DEVICE, dtype=torch.bfloat16)
    k, v = (torch.randn((length, KV_HEADS, DIM), device=DEVICE, dtype=torch.bfloat16) for _ in range(2))
    cache, pages = make_cache(k, v, "fp8_e4m3")
    cache[:, 1:].copy_(cache[:, :1])
    out = torch.empty_like(q)
    gate = torch.randn_like(q)
    gated = torch.empty_like(q)
    slots = torch.zeros(1, device=DEVICE, dtype=torch.int64)
    rule, = rules("sm120_flash_paged_fp8")
    bm, bn, stages = (rule[key] for key in ("tile_m", "tile_n", "num_stages"))
    grid = (triton.cdiv(length, bm // GROUP) * KV_HEADS,)
    plain = partial(_launch_prefill, q, cache, pages, slots, out, grid, rule, bm, bn, stages)

    def launch(layer):
        return flash_paged_fp8_sm120[grid](
            q, cache, pages, slots, None, None, gated, length, layer, *STRIDES, *STRIDES,
            KV_HEADS, GROUP, PAGE, cache.shape[3], LAYERS, bm, bn, stages, LOG2_SCALE, False,
            gate, *STRIDES, **compile_options(rule),
        )

    kernels = {"plain": resource_use(plain(0)), "gated": resource_use(launch(0))}
    assert_gate(gate, out, gated)
    key, value = _read_fp8(cache, pages)
    error = fp32_error(q[:1024], key[:1024], value[:1024], out[:1024])
    tail = 128
    keys = key.repeat_interleave(GROUP, dim=1).transpose(0, 1)
    values = value.repeat_interleave(GROUP, dim=1).transpose(0, 1)
    score = (q[-tail:].float().transpose(0, 1) @ keys.transpose(1, 2)) * DIM ** -0.5
    pos = torch.arange(length, device=DEVICE)
    score.masked_fill_(pos > pos[-tail:, None], -torch.inf)
    reference = (score.softmax(dim=-1) @ values).transpose(0, 1)
    tail_error = ((out[-tail:].float() - reference).norm() / reference.norm()).item()
    numerics_pass = max(error["relative_l2"], tail_error) < 0.005

    def layers():
        for layer in range(LAYERS):
            launch(layer)

    milliseconds = time_twice(layers) if numerics_pass and all(map(spill_free, kernels.values())) else []
    flops = LAYERS * Q_HEADS * DIM * 2 * length * (length + 1)
    return {"prefix_error": error, "tail_relative_l2": tail_error, "gate_bit_exact": True, "resources": kernels,
            "ms": milliseconds, "tflops": [flops / (ms * 1e9) for ms in milliseconds]}


def verify_decode():
    bases = (0, 1, 31, 63, 64, 247, 255, 256, 8191, 8192, 65535, 131071, 262143, 262144)
    capacity = triton.cdiv(max(bases) + 16, PAGE) * PAGE
    k, v = (torch.randn((capacity, KV_HEADS, DIM), device=DEVICE, dtype=torch.bfloat16) for _ in range(2))
    cache, pages = make_cache(k, v, "fp8_e4m3")
    cache[:, 1:].copy_(cache[:, :1])
    del k, v
    decode = PackedDecode(cache, pages, "fp8_e4m3")
    query = torch.randn((16, Q_HEADS, DIM), device=DEVICE, dtype=torch.bfloat16)
    gate = torch.randn_like(query)
    out = torch.empty_like(query)
    gated = torch.empty_like(query)
    singles = torch.empty_like(query)

    def launch(q, g, target, layer):
        count = len(q)
        bm, bn, stages = (decode.rule[key] for key in ("tile_m", "tile_n", "num_stages"))
        grid = (KV_HEADS * decode.splits * triton.cdiv(count, bm // GROUP),)
        split = decode.split[grid](
            q, cache, pages, decode.slots, None, None, decode.m, decode.l, decode.acc, count, layer,
            *STRIDES, KV_HEADS, GROUP, PAGE, cache.shape[3], LAYERS, bm, bn, stages, decode.splits,
            LOG2_SCALE, False, **compile_options(decode.rule),
        )
        reduce = gqa_decode_fp8_reduce[(count * Q_HEADS * (DIM // 32),)](
            decode.m, decode.l, decode.acc, target, count, *STRIDES, Q_HEADS, decode.splits, g, *STRIDES,
            num_warps=4,
        )
        return split, reduce

    for base in bases:
        for i in range(16):
            decode.slots.fill_(base + i)
            decode.launch(query[i:i + 1], singles[i:i + 1], 0)
        decode.slots.fill_(base)
        for width in range(1, 17):
            split, reduce_plain = decode.launch(query[:width], out[:width], 0)
            assert torch.equal(singles[:width].view(torch.int16), out[:width].view(torch.int16)), (base, width)
            reduce = gqa_decode_fp8_reduce[(width * Q_HEADS * (DIM // 32),)](
                decode.m, decode.l, decode.acc, gated[:width], width, *STRIDES, Q_HEADS, decode.splits,
                gate[:width], *STRIDES, num_warps=4,
            )
            assert_gate(gate[:width], out[:width], gated[:width])
    kernels = record_resources({"split": split, "gated_reduce": reduce, "plain_reduce": reduce_plain})
    decode.slots.fill_(262144)
    milliseconds = {}
    for width in range(1, 9):
        def layers(width=width):
            for layer in range(LAYERS):
                launch(query[:width], gate[:width], gated[:width], layer)

        milliseconds[width] = time_twice(layers)
    return {"bases": bases, "widths": list(range(1, 17)), "bf16_lane_mismatches": 0,
            "resources": kernels, "ms_at_256k": milliseconds}


def verify_compact():
    gate_rule, down_rule = sorted(rules("sm120_compact_m8"), key=lambda r: bool(r.get("fusion_role")))
    hidden, inter, experts, depth = 2048, 512, 8, 40
    slab = triton.cdiv(inter * (hidden // 2 + hidden // 16) + 4, 128) * 128
    weights = torch.randint(256, (depth, experts, 3 * slab), device=DEVICE, dtype=torch.uint8)
    for offset, n, k in ((0, inter, hidden), (slab, inter, hidden), (2 * slab, hidden, inter)):
        end = offset + n * (k // 2 + k // 16)
        weights[..., offset + n * (k // 2):end] = 56
        weights[..., end:end + 4].view(torch.float32).fill_(1 / k)
    slots = torch.arange(experts, device=DEVICE, dtype=torch.int64) * (3 * slab)
    codes = torch.randint(256, (16, hidden // 2), device=DEVICE, dtype=torch.uint8)
    scales = torch.full((16, hidden // 16), 56, device=DEVICE, dtype=torch.uint8)
    xg = torch.ones(16, device=DEVICE)
    count = torch.tensor([experts, 0], device=DEVICE, dtype=torch.int32)
    offsets = torch.empty(385, device=DEVICE, dtype=torch.int32)
    offsets[129:129 + experts] = torch.arange(experts, device=DEVICE, dtype=torch.int32)
    routes = torch.arange(experts, device=DEVICE, dtype=torch.int32)
    activation = torch.empty((16 * experts, inter), device=DEVICE, dtype=torch.bfloat16)
    ac = torch.empty((16 * experts, inter // 2), device=DEVICE, dtype=torch.uint8)
    asc = torch.empty((16 * experts, inter // 16), device=DEVICE, dtype=torch.uint8)
    ag = torch.empty(16 * experts, device=DEVICE)
    parts = torch.empty((16, experts, hidden), device=DEVICE, dtype=torch.bfloat16)
    geometry = None

    def set_width(width):
        nonlocal geometry
        offsets[:experts + 1] = torch.arange(experts + 1, device=DEVICE, dtype=torch.int32) * width
        ts = torch.arange(width, device=DEVICE, dtype=torch.int32).repeat(experts)
        rs = routes.repeat_interleave(width)
        geometry = ts, rs

    def launch(layer, candidate):
        ts, rs = geometry
        bases = resident_bases[layer]
        gate_options = compile_options(gate_rule) if candidate else {"num_warps": 4, "num_stages": 3}
        down_options = compile_options(down_rule) if candidate else {"num_warps": 4, "num_stages": 2}
        sm = torch.cuda.get_device_properties(0).multi_processor_count
        gate_kernel = moe.compact_gate_up_swiglu_fp4[(4 * sm,)](
            offsets, ts, bases, count, codes, scales, xg, activation, 0, slab, inter, hidden,
            16, 32, 256, gate_options["num_stages"], PDL=False, **gate_options,
        )
        quant_kernel = moe.compact_quantize_act_fp4[(8 if candidate else 32,)](
            offsets, count, activation, ac, asc, ag, inter, 16 if candidate else 4, PDL=False, num_warps=4,
        )
        down_kernel = moe.compact_down_fp4[(sm * (6 if candidate else 4),)](
            offsets, ts, rs, bases, count, ac, asc, ag, parts, 2 * slab, experts, hidden, inter,
            16, 32 if candidate else 64, 256, 2, PDL=False, WARPS=down_options["num_warps"], **down_options,
        )
        return gate_kernel, quant_kernel, down_kernel

    # Compute pointer arrays before capture to keep the measurement on the three MoE phases.
    resident_bases = [weights[i].data_ptr() + slots for i in range(depth)]
    for width in range(1, 17):
        set_width(width)
        launch(0, False)
        reference = parts[:width].clone()
        gate_reference = activation[:width * experts].clone()
        current = launch(0, True)
        torch.testing.assert_close(parts[:width], reference, rtol=0, atol=0)
        torch.testing.assert_close(activation[:width * experts], gate_reference, rtol=0, atol=0)
        if width == 1:
            single = parts[0].clone()
        torch.testing.assert_close(parts[0], single, rtol=0, atol=0)
    kernels = record_resources(dict(zip(("gate", "quant", "down"), current, strict=True)))
    set_width(1)

    def layers(candidate):
        for layer in range(depth):
            launch(layer, candidate)

    return {"resources": kernels, "candidate_ms": time_twice(partial(layers, True)),
            "baseline_ms": time_twice(partial(layers, False))}


@triton.jit(do_not_specialize=["tokens"])
def _gdn_phase(
    qkv, z, b, a, log_rate, bias, gamma, initial, state, result, wy, qk, core, tokens,
    HEADS: tl.constexpr, KEY_HEADS: tl.constexpr, STRIDE: tl.constexpr,
    PHASE: tl.constexpr, CHUNK: tl.constexpr,
):
    gdn.dispatch_sm120_chunked_wy_phase(
        qkv, z, b, a, log_rate, bias, gamma, initial, state, result, wy, qk, core, tokens,
        HEADS, KEY_HEADS, STRIDE, tl.bfloat16, tl.bfloat16, tl.bfloat16,
        False, True, False, True, True, False, 1e-6, 1e-6, PHASE, CHUNK,
    )


def verify_gdn():
    n, heads, key_heads = 8192, 32, 16
    stride = (heads + 2 * key_heads) * 128
    qkv = torch.randn((n, stride), device=DEVICE, dtype=torch.bfloat16)
    z = torch.randn((n, heads, 128), device=DEVICE, dtype=torch.bfloat16)
    b, a = (torch.randn((n, heads), device=DEVICE, dtype=torch.bfloat16) for _ in range(2))
    log_rate = torch.empty(heads, device=DEVICE).uniform_(-5, -1)
    bias = torch.zeros_like(log_rate)
    gamma = torch.ones(128, device=DEVICE, dtype=torch.bfloat16)
    initial = torch.zeros((heads, 128, 128), device=DEVICE)
    sm = torch.cuda.get_device_properties(0).multi_processor_count

    def make_run(chunk):
        chunks = triton.cdiv(n, chunk)
        scratch = torch.empty((chunks, heads, chunk, 2 * chunk + 4), device=DEVICE, dtype=torch.float16)
        qk = torch.empty((chunks, key_heads, chunk, 256), device=DEVICE, dtype=torch.float16)
        core = torch.empty((n, heads, 128), device=DEVICE)
        result = torch.empty_like(z)
        state = torch.empty_like(initial)

        phases = (("prepare", 6 * sm), ("invert", 6 * sm), ("update", 4 * heads), ("norm", 6 * sm))

        def run():
            kernels = {}
            for phase, (name, blocks) in enumerate(phases):
                if name == "invert" and chunk == 32:
                    continue
                try:
                    kernels[name] = _gdn_phase[(blocks,)](
                        qkv, z, b, a, log_rate, bias, gamma, initial, state, result, scratch, qk, core, n,
                        heads, key_heads, stride, phase, chunk, num_warps=4,
                    )
                except (RuntimeError, triton.runtime.errors.OutOfResources) as error:
                    raise RuntimeError(f"chunk={chunk} {name}: {error}") from error
            return kernels

        return run, result, state

    baseline, baseline_out, baseline_state = make_run(32)
    candidate, candidate_out, candidate_state = make_run(64)
    baseline_kernels = {name: resource_use(kernel) for name, kernel in baseline().items()}
    kernels = {name: resource_use(kernel) for name, kernel in candidate().items()}
    cosines = {
        name: torch.nn.functional.cosine_similarity(before.double().flatten(), after.double().flatten(), dim=0).item()
        for name, before, after in (("output", baseline_out, candidate_out),
                                    ("state", baseline_state, candidate_state))
    }
    numerics_pass = min(cosines.values()) >= 0.9999
    return {"cosines": cosines, "resources": kernels, "baseline_resources": baseline_kernels,
            "baseline_ms": time_twice(baseline) if numerics_pass else [],
            "candidate_ms": time_twice(candidate) if numerics_pass else []}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    suites = {"flash": verify_flash, "decode": verify_decode, "moe": verify_compact, "gdn": verify_gdn}
    parser.add_argument("--only", choices=tuple(suites), action="append")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not torch.cuda.is_available() or torch.cuda.get_device_capability(0) != (12, 0):
        parser.error("CUDA device 0 must be SM120")
    torch.cuda.set_device(0)
    torch.manual_seed(20261230)
    torch.set_float32_matmul_precision("highest")
    props = torch.cuda.get_device_properties(0)
    report = {"device": props.name, "sms": props.multi_processor_count, "torch": torch.__version__,
              "driver": subprocess.check_output(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                                                text=True).splitlines()[0],
              "flagmega": git_revision(Path(__file__).resolve().parents[5]),
              "flagtree": git_revision(Path(triton.__file__).parent)}
    failures = []
    for name in args.only or suites:
        try:
            report[name] = suites[name]()
        except (AssertionError, RuntimeError) as error:
            failures.append(f"{name}: {error}")
    if "flash" in report:
        flash = report["flash"]
        if not all(map(spill_free, flash["resources"].values())):
            failures.append("Flash prefill spilled")
        if max(flash["prefix_error"]["relative_l2"], flash["tail_relative_l2"]) >= 0.005:
            failures.append("Flash prefill exceeded the relative L2 limit of 0.005")
        if flash["ms"] and (max(flash["ms"]) > 40 or min(flash["tflops"]) < 138):
            failures.append("Flash prefill missed 40 ms / 138 TFLOPS")
    if "decode" in report and max(max(runs) for runs in report["decode"]["ms_at_256k"].values()) > 7:
        failures.append("FP8 decode exceeded 7 ms for 10 layers at 256K")
    if "gdn" in report:
        gdn_report = report["gdn"]
        if min(gdn_report["cosines"].values()) < 0.9999:
            failures.append("GDN chunk=64 fell below 0.9999 cosine against chunk=32")
        if not all(map(spill_free, gdn_report["resources"].values())):
            failures.append("GDN chunk=64 spilled")
        if gdn_report["candidate_ms"] and min(gdn_report["baseline_ms"]) < 1.35 * max(gdn_report["candidate_ms"]):
            failures.append("GDN chunk=64 missed the 1.35x speedup")
    if "moe" in report and max(report["moe"]["candidate_ms"]) > 1.5:
        failures.append("Compact MoE exceeded 1.5 ms for 40 layers at T=1")
    report["failures"] = failures
    payload = json.dumps(report, indent=2)
    print(payload)
    if args.output:
        args.output.write_text(payload + "\n")
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
