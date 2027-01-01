#!/usr/bin/env python3
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""GPU 0 numerical gates and CUDA-graph microbenchmarks for MiniCPM-o Wave 2B.

Run from the repository root with its src/ first on PYTHONPATH. Pass the
trusted g001 prefill artifact to benchmark both resident MoE phases on the
same synthetic 8K route worklist and weights.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import subprocess
import sys
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import triton
import triton.language as tl
import triton.testing

from flagmega.compiler.ops.attention.codegen.triton.kernels.platforms.nvidia.sm120.flash_paged_fp8 import (
    flash_paged_fp8_sm120,
)
from flagmega.compiler.ops.attention.codegen.triton.kernels.platforms.nvidia.sm120.gqa_decode_fp8 import (
    gqa_decode_fp8_split_k,
)
from flagmega.compiler.ops.attention.codegen.triton.kernels.platforms.nvidia.sm120.gqa_decode_int8 import (
    gqa_decode_packed_reduce,
    gqa_decode_packed_split_k,
)
from flagmega.compiler.ops.attention.codegen.triton.kernels.platforms.nvidia.sm120.verify_state import (
    _flush_pending_gdn,
)
from flagmega.compiler.ops.attention.codegen.triton.kernels.portable.pack_fp8 import store_fp8_kv_row
from flagmega.compiler.ops.moe.codegen.triton.kernels.platforms.nvidia.sm120 import nvfp4_moe_prefill
from flagmega.compiler.ops.recurrent.codegen.triton.kernels.platforms.nvidia.sm120.gdn_chunked_wy import (
    sm120_verify_scan_head,
)
from flagmega.ir.schemas.states.paged_attention import PagedAttentionStateConfig
from flagmega.ir.schemas.states.speculative_verify import GDN_TRACE_LAYOUT, MAX_SMALL_T

DEVICE = "cuda:0"
PAGE = 256
KV_HEADS = 2
Q_HEADS = 16
DIM = 256
GROUP = Q_HEADS // KV_HEADS
LAYERS = 10
STRIDES = (Q_HEADS * DIM, DIM, 1)
LOG2_SCALE = DIM ** -0.5 * 1.4426950408889634
WIDTHS = (1, 2, 4, 8, 12, 16)
BASES = (0, 63, 64, 8191, 8192, 262143, 262144)
TARGET = "nvidia-sm120"
G001_ARTIFACT = Path("/mnt/home-nas/resource/ml/flagmega-minicpm-o55-local/artifacts/minicpm-o55-g001")


def flagmega(*args):
    return subprocess.check_output([sys.executable, "-m", "flagmega", *args, "--json"], text=True)


def rules(variant):
    return json.loads(flagmega("query", "schedule", "--target", TARGET, "--variant", variant))["result"]["rules"]


def compile_options(rule):
    return {name: rule[name] for name in ("num_warps", "num_stages", "maxnreg") if name in rule}


def resource_use(kernel):
    """Read the assembled image, including its stack and PTXAS spill counters."""
    with TemporaryDirectory() as directory:
        path = Path(directory) / "kernel.cubin"
        path.write_bytes(kernel.asm["cubin"])
        usage = subprocess.check_output(["cuobjdump", "--dump-resource-usage", str(path)], text=True)
    values = {}
    for field in ("REG", "STACK", "LOCAL"):
        match = re.search(rf"\b{field}:(\d+)", usage)
        if match is None:
            raise RuntimeError(f"Missing {field} in cuobjdump output: {usage}")
        values[field.lower()] = int(match[1])
    return {
        **values, "shared": kernel.metadata.shared,
        "spill_load_bytes": kernel.metadata.ptxas_spill_load_bytes,
        "spill_store_bytes": kernel.metadata.ptxas_spill_store_bytes,
    }


def spill_free(resources):
    return all(resources[key] == 0 for key in ("local", "stack", "spill_load_bytes", "spill_store_bytes"))


def timed(fn):
    return [triton.testing.do_bench_cudagraph(fn, rep=100) for _ in range(2)]


@triton.jit
def _write_fp8(source, cache, pages, layers: tl.constexpr, rows: tl.constexpr, kind: tl.constexpr,
               page_size: tl.constexpr, heads: tl.constexpr, dim: tl.constexpr):
    row = tl.program_id(0)
    token = row // heads
    page = tl.load(pages + token // page_size).to(tl.int64)
    plane_size: tl.constexpr = rows * heads * dim
    scale_offset: tl.constexpr = page_size * heads * dim
    plane = cache + (page * layers * 2 + kind) * plane_size
    store_fp8_kv_row(source + row * dim, plane, row % (page_size * heads), 1, scale_offset, dim)


def make_cache(k, v, codec):
    pages = k.shape[0] // PAGE
    table = torch.randperm(pages, device=DEVICE, dtype=torch.int32)
    config = PagedAttentionStateConfig(
        LAYERS, KV_HEADS, DIM, block_size=PAGE, num_blocks=pages, cache_dtype="uint8", kv_quant=codec,
    )
    rows = config.storage_block_rows
    cache = torch.empty((pages, LAYERS, 2, rows, KV_HEADS, DIM), dtype=torch.uint8, device=DEVICE)
    for kind, source in enumerate((k, v)):
        if codec == "fp8_e4m3":
            _write_fp8[(source.shape[0] * KV_HEADS,)](source, cache, table, LAYERS, rows, kind, PAGE, KV_HEADS, DIM, num_warps=4)
        else:
            x = source.float().reshape(pages, PAGE, KV_HEADS, DIM // 64, 64)
            scale = (x.abs().amax(dim=-1).clamp_min(1e-12) / 127).half()
            quant = (x / scale.float()[..., None]).round().clamp(-127, 127).to(torch.int8)
            cache[table.long(), 0, kind, :PAGE] = quant.view(torch.uint8).reshape(pages, PAGE, KV_HEADS, DIM)
            cache[table.long(), 0, kind, PAGE:] = scale.view(torch.uint8).reshape(
                pages, rows - PAGE, KV_HEADS, DIM,
            )
    cache[:, 1:].copy_(cache[:, :1].expand(-1, LAYERS - 1, -1, -1, -1, -1))
    return cache, table


def _read_fp8(cache, table):
    payload = cache[table.long(), 0]
    data = payload[:, :, :PAGE].view(torch.float8_e4m3fn).float()
    scale = payload[:, :, PAGE:].contiguous().view(torch.float16).reshape(-1, 2, PAGE, KV_HEADS)
    values = (data * scale[..., None].float()).transpose(0, 1)
    return tuple(plane.reshape(-1, KV_HEADS, DIM) for plane in values)


def fp32_error(q, k, v, actual):
    """Compare every output, using only a block of FP32 attention scores at a time."""
    n = q.shape[0]
    keys = k.float().repeat_interleave(GROUP, dim=1).transpose(0, 1)
    values = v.float().repeat_interleave(GROUP, dim=1).transpose(0, 1)
    col = torch.arange(n, device=DEVICE)
    sum_error = torch.zeros((), device=DEVICE)
    sum_reference = torch.zeros_like(sum_error)
    max_abs = torch.zeros_like(sum_error)
    for begin in range(0, n, 128):
        end = min(begin + 128, n)
        row = col[begin:end]
        scores = (q[begin:end].float().transpose(0, 1) @ keys[:, :end].transpose(1, 2)) * DIM ** -0.5
        scores.masked_fill_(col[:end] > row[:, None], -torch.inf)
        reference = (scores.softmax(dim=-1) @ values[:, :end]).transpose(0, 1)
        error = actual[begin:end].float() - reference
        sum_error += error.square().sum()
        sum_reference += reference.square().sum()
        max_abs = torch.maximum(max_abs, error.abs().amax())
    return {"relative_l2": (sum_error / sum_reference).sqrt().item(), "max_abs_diff": max_abs.item()}


def _launch_prefill(q, cache, pages, slots, out, grid, rule, bm, bn, stages, layer):
    return flash_paged_fp8_sm120[grid](
        q, cache, pages, slots, None, None, out, len(q), layer, *STRIDES, *STRIDES,
        KV_HEADS, GROUP, PAGE, cache.shape[3], LAYERS, bm, bn, stages, LOG2_SCALE, False,
        **compile_options(rule),
    )


def verify_prefill(failures):
    rule, = rules("sm120_flash_paged_fp8")
    bm, bn, stages = (rule[key] for key in ("tile_m", "tile_n", "num_stages"))
    results = []
    for n in (128, 1024, 8192):
        q = torch.randn((n, Q_HEADS, DIM), device=DEVICE, dtype=torch.bfloat16)
        k, v = (torch.randn((n, KV_HEADS, DIM), device=DEVICE, dtype=torch.bfloat16) for _ in range(2))
        cache, pages = make_cache(
            torch.nn.functional.pad(k, (0, 0, 0, 0, 0, (-n) % PAGE)),
            torch.nn.functional.pad(v, (0, 0, 0, 0, 0, (-n) % PAGE)), "fp8_e4m3",
        )
        out = torch.empty_like(q)
        slots = torch.zeros(1, device=DEVICE, dtype=torch.int64)
        grid = (triton.cdiv(n, bm // GROUP) * KV_HEADS,)

        launch = partial(
            _launch_prefill, q, cache, pages, slots, out, grid, rule, bm, bn, stages,
        )
        kernel = launch(0)
        resources = resource_use(kernel)
        key, value = _read_fp8(cache, pages)
        input_error = fp32_error(q, k, v, out)
        cache_error = fp32_error(q, key[:n], value[:n], out)
        result = {"length": n, "input_fp32_error": input_error, "dequantized_kv_fp32_error": cache_error,
                  "cubin": resources}
        if not input_error["relative_l2"] < 0.01:
            failures.append(f"prefill length {n} exceeded 1e-2 relative L2 against FP32 input reference")
        if not spill_free(resources):
            failures.append(f"prefill length {n} spilled")

        if n == 8192:
            def ten_layers(launch=launch):
                for layer in range(LAYERS):
                    launch(layer)

            ms = timed(ten_layers)
            flops = LAYERS * Q_HEADS * DIM * 2 * n * (n + 1)
            tflops = [flops / (value_ms * 1e9) for value_ms in ms]
            result.update({"ten_layers_ms": ms, "tflops": tflops})
            if max(ms) > 45 or min(tflops) < 130:
                failures.append("8K prefill missed the 45 ms / 130 TFLOPS targets")
        results.append(result)
    return results


class PackedDecode:
    def __init__(self, cache, pages, codec):
        is_fp8 = codec == "fp8_e4m3"
        self.split = gqa_decode_fp8_split_k if is_fp8 else gqa_decode_packed_split_k
        variant = "sm120_gqa_decode_fp8" if is_fp8 else "sm120_gqa_decode_packed"
        self.rule, = rules(variant)
        self.cache = cache
        self.pages = pages
        self.splits = 36
        self.slots = torch.zeros((1,), device=DEVICE, dtype=torch.int64)
        shape = (self.splits, max(WIDTHS), Q_HEADS)
        self.m = torch.empty(shape, device=DEVICE, dtype=torch.float32)
        self.l = torch.empty_like(self.m)
        self.acc = torch.empty((*shape, DIM), device=DEVICE, dtype=torch.float32)

    def launch(self, query, out, layer):
        width = query.shape[0]
        bm, bn, stages = (self.rule[key] for key in ("tile_m", "tile_n", "num_stages"))
        grid = (KV_HEADS * self.splits * triton.cdiv(width, bm // GROUP),)
        split = self.split[grid](
            query, self.cache, self.pages, self.slots, None, None, self.m, self.l, self.acc, width, layer,
            *STRIDES, KV_HEADS, GROUP, PAGE, self.cache.shape[3], LAYERS, bm, bn, stages, self.splits,
            LOG2_SCALE, False, **compile_options(self.rule),
        )
        reduce = gqa_decode_packed_reduce[(width * Q_HEADS * (DIM // 32),)](
            self.m, self.l, self.acc, out, width, *STRIDES, Q_HEADS, self.splits, num_warps=4,
        )
        return split, reduce


def verify_decode(codec, failures):
    capacity = triton.cdiv(max(BASES) + max(WIDTHS), PAGE) * PAGE
    k, v = (torch.randn((capacity, KV_HEADS, DIM), device=DEVICE, dtype=torch.bfloat16) for _ in range(2))
    cache, pages = make_cache(k, v, codec)
    decode = PackedDecode(cache, pages, codec)
    query = torch.randn((max(WIDTHS), Q_HEADS, DIM), device=DEVICE, dtype=torch.bfloat16)
    out = torch.empty_like(query)
    singles = torch.empty_like(query)
    comparisons = []
    for base in BASES:
        for i in range(len(query)):
            decode.slots.fill_(base + i)
            decode.launch(query[i:i + 1], singles[i:i + 1], 0)
        decode.slots.fill_(base)
        for width in WIDTHS[1:]:
            split, reduce = decode.launch(query[:width], out[:width], 0)
            result = out[:width]
            reference = singles[:width]
            max_abs = (result.float() - reference.float()).abs().amax().item()
            lanes = (result.view(torch.int16) != reference.view(torch.int16)).sum().item()
            comparisons.append({"base": base, "width": width, "max_abs_diff": max_abs, "bf16_lane_mismatches": lanes})
            if max_abs != 0.0 or lanes != 0:
                failures.append(f"{codec} width invariance failed at base={base}, T={width}")

    decode.slots.fill_(262144)
    timings = {}
    for width in WIDTHS:
        def ten_layers(width=width):
            for layer in range(LAYERS):
                decode.launch(query[:width], out[:width], layer)

        ms = timed(ten_layers)
        timings[width] = ms
        if codec == "fp8_e4m3" and width <= 8 and max(ms) > 9:
            failures.append(f"{codec} decode T={width} exceeded 9 ms across ten layers")
    resources = resource_use(split)
    if codec == "fp8_e4m3" and not spill_free(resources):
        failures.append("FP8 packed split-K spilled")
    return {"comparisons": comparisons, "ten_layers_ms_at_base_262144": timings,
            "split_cubin": resources, "reduce_cubin": resource_use(reduce)}


def load_g001(artifact):
    flagmega("artifact", "verify", str(artifact))
    manifest = json.loads((artifact / "artifact.json").read_text())
    bucket = next(item for item in manifest["buckets"] if item["id"] == "prefill")
    program = next(item for item in bucket["codegen"]["program_sources"] if item["symbol"].endswith("_gate_up"))
    entry = importlib.util.spec_from_file_location("_wave2b_g001", artifact / program["source"])
    module = importlib.util.module_from_spec(entry)
    entry.loader.exec_module(module)
    baseline = module._flagmega_load_bundled(nvfp4_moe_prefill.__name__)
    return baseline, bucket["semantic_hash"]


def verify_moe(artifact, failures):
    baseline, semantic_hash = load_g001(artifact)
    candidate = nvfp4_moe_prefill
    gate_rule, down_rule = sorted(rules("sm120_prefill_w4a4"), key=lambda r: bool(r.get("fusion_role")))
    n, hidden, inter, experts, top_k = 8192, 2048, 512, 256, 8
    rows = n * top_k
    rows_per_expert = rows // experts
    offsets = torch.arange(experts + 1, device=DEVICE, dtype=torch.int32) * rows_per_expert
    sorted_tokens = torch.arange(n, device=DEVICE, dtype=torch.int32).repeat(top_k)
    sorted_routes = torch.arange(top_k, device=DEVICE, dtype=torch.int32).repeat_interleave(n)
    scores = torch.full((n, top_k), 1 / top_k, dtype=torch.float32, device=DEVICE)
    gu_size = triton.cdiv(inter * (hidden // 2 + hidden // 16) + 4, 128) * 128
    d_size = triton.cdiv(hidden * (inter // 2 + inter // 16) + 4, 128) * 128
    slot_bytes = 2 * gu_size + d_size
    weights = torch.randint(256, (experts, slot_bytes), device=DEVICE, dtype=torch.uint8)
    for offset, cols, width in ((0, inter, hidden), (gu_size, inter, hidden), (2 * gu_size, hidden, inter)):
        scale_begin = offset + cols * (width // 2)
        scale_end = scale_begin + cols * (width // 16)
        weights[:, scale_begin:scale_end] = 56  # e4m3 1.0
        weights[:, scale_end:scale_end + 4].view(torch.float32).fill_(1 / width)
    slots = torch.arange(experts, device=DEVICE, dtype=torch.int64) * slot_bytes
    x_code = torch.randint(256, (n, hidden // 2), device=DEVICE, dtype=torch.uint8)
    x_scale = torch.full((n, hidden // 16), 56, device=DEVICE, dtype=torch.uint8)
    x_global = torch.ones(n, device=DEVICE)
    act_code = torch.randint(256, (rows, inter // 2), device=DEVICE, dtype=torch.uint8)
    act_scale = torch.full((rows, inter // 16), 56, device=DEVICE, dtype=torch.uint8)
    act_global = torch.ones(rows, device=DEVICE)
    act_out = torch.empty((rows, inter), device=DEVICE, dtype=torch.bfloat16)
    acc_out = torch.zeros((n, hidden), device=DEVICE, dtype=torch.int32)

    def gate(module, rule):
        bm, bn, bk, stages, warps = (rule[k] for k in ("tile_m", "tile_n", "tile_k", "num_stages", "num_warps"))
        tasks = offsets // bm
        return partial(
            module.grouped_gate_up_swiglu_bf16[(144,)], weights, weights, slots, offsets, sorted_tokens,
            x_code, x_scale, x_global, act_out, 0, gu_size, experts, inter, hidden, bm, bn, bk, stages,
            WARPS_M=2, WARPS_N=warps // 2, STAGE_MODE=1, TaskOffsets=tasks, **compile_options(rule),
        )

    active = torch.cat((torch.zeros(experts + 1, dtype=torch.int32, device=DEVICE),
                        torch.tensor([experts], dtype=torch.int32, device=DEVICE),
                        torch.arange(experts, dtype=torch.int32, device=DEVICE)))

    def down(module, rule):
        bm, bn, warps = (rule[k] for k in ("tile_m", "tile_n", "num_warps"))
        inner = (rule["tile_k"], rule["num_stages"]) if module is candidate else ()
        return partial(
            module.grouped_down_fp4[(144,)], weights, weights, slots, offsets, sorted_tokens, sorted_routes,
            scores, act_code, act_scale, act_global, acc_out, 2 * gu_size, experts, top_k, hidden, inter,
            bm, bn, *inner, WARPS_M=1, WARPS_N=warps, STAGE_MODE=1, TaskOffsets=active, **compile_options(rule),
        )

    old_gate = {"tile_m": 64, "tile_n": 64, "tile_k": 256, "num_stages": 2, "num_warps": 4}
    old_down = {"tile_m": 32, "tile_n": 128, "num_warps": 4}
    results = {"g001_prefill_semantic_hash": semantic_hash, "rows": n, "routes": rows}
    for name, current, old, output in (
        ("gate_up_stage_1", gate(candidate, gate_rule), gate(baseline, old_gate), act_out),
        ("down_stage_1", down(candidate, down_rule), down(baseline, old_down), acc_out),
    ):
        output.zero_()
        old_kernel = old()
        reference = output.clone()
        output.zero_()
        new_kernel = current()
        torch.testing.assert_close(output, reference, rtol=0, atol=0)
        resources = resource_use(new_kernel)
        if not spill_free(resources) or resources["reg"] > 192:
            failures.append(f"{name} exceeded the 192-register / zero-spill gate")
        results[name] = {
            "g002_cubin": resources, "g001_cubin": resource_use(old_kernel),
            "g001_ms": timed(old), "g002_ms": timed(current),
        }
    return results


def verify_lazy_gdn():
    layers, _, heads = GDN_TRACE_LAYOUT["gdn_trace_decay"][0]
    key_heads = heads // 2
    dim = 128
    width = (2 * key_heads + heads) * dim
    capacity = MAX_SMALL_T
    qkv = torch.randn((4, width), device=DEVICE, dtype=torch.bfloat16)
    z = torch.randn((4, heads, dim), device=DEVICE, dtype=torch.bfloat16)
    beta = torch.randn((4, heads), device=DEVICE, dtype=torch.bfloat16)
    decay = torch.randn_like(beta)
    rate = torch.zeros(heads, device=DEVICE, dtype=torch.float32)
    bias = torch.zeros_like(rate)
    norm = torch.ones(dim, device=DEVICE, dtype=torch.bfloat16)
    initial = torch.randn((heads, dim, dim), device=DEVICE, dtype=torch.float32)
    keys = torch.zeros((capacity, heads, dim), device=DEVICE, dtype=torch.float32)
    delta = torch.zeros_like(keys)
    decays = torch.zeros((2 * layers, capacity, heads), device=DEVICE, dtype=torch.float32)
    out = torch.empty_like(z)
    keep = 2

    def scan(state, k, d, g, result, tokens, lazy):
        return sm120_verify_scan_head[(heads,)](
            qkv, z, beta, decay, rate, bias, norm, state, k, d, g, result, tokens,
            heads, key_heads, width, tl.bfloat16, tl.bfloat16, tl.bfloat16,
            False, True, True, True, True, False, 1e-6, 1e-6, capacity, lazy, num_warps=8,
        )

    scan(initial, keys, delta, decays, out, 4, False)
    eager_state = initial.clone()
    eager_keys, eager_delta, eager_decays = keys.clone(), delta.clone(), decays.clone()
    eager_out = torch.empty_like(out)
    _flush_pending_gdn[(heads,)](
        eager_state, eager_keys, eager_delta, eager_decays, keep, capacity, num_warps=8,
    )
    scan(eager_state, eager_keys, eager_delta, eager_decays, eager_out, 1, False)
    decays[layers, 0].fill_(-keep)
    scan(initial, keys, delta, decays, out, 1, True)
    torch.testing.assert_close(out[0], eager_out[0], rtol=0, atol=0)
    torch.testing.assert_close(initial, eager_state, rtol=0, atol=0)
    assert not decays[layers, 0].any().item()
    return {"deferred_commit_matches_eager": True}


def git_revision(directory):
    return subprocess.check_output(["git", "-C", str(directory), "rev-parse", "HEAD"], text=True).strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--g001-artifact", type=Path, default=G001_ARTIFACT)
    parser.add_argument("--output", type=Path, help="Also write the JSON report to this path.")
    args = parser.parse_args()
    if not torch.cuda.is_available() or torch.cuda.get_device_capability(0) != (12, 0):
        parser.error("CUDA device 0 must be SM120.")
    torch.cuda.set_device(0)
    torch.manual_seed(20261230)
    torch.set_float32_matmul_precision("highest")
    failures = []
    props = torch.cuda.get_device_properties(0)
    report = {
        "target": TARGET, "device": props.name, "sm_count": props.multi_processor_count,
        "flagmega": git_revision(Path(__file__).resolve().parents[4]),
        "flagtree": git_revision(Path(triton.__file__).parent),
        "torch": torch.__version__, "cuda": torch.version.cuda, "triton": triton.__version__,
        "prefill": verify_prefill(failures),
        "decode_fp8_e4m3": verify_decode("fp8_e4m3", failures),
        "decode_int8_g64": verify_decode("int8_g64", failures),
        "moe": verify_moe(args.g001_artifact, failures),
        "lazy_gdn": verify_lazy_gdn(),
        "failures": failures,
    }
    result = json.dumps(report, indent=2)
    print(result)
    if args.output:
        args.output.write_text(result + "\n")
    assert not failures, "\n".join(failures)


if __name__ == "__main__":
    main()
