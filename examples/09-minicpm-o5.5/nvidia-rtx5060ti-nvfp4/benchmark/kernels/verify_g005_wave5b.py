#!/usr/bin/env python3
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Run the Wave 5B kernel acceptance gates on an RTX 5060 Ti.

Put this worktree's src directory first on PYTHONPATH. Select an exclusive
CUDA device before running. Timings cover ten attention layers per graph replay.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import triton
import triton.language as tl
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
    git_revision,
    make_cache,
    resource_use,
    spill_free,
)
from verify_g003_wave3b import assert_gate, time_twice

from flagmega.compiler.ops.attention.codegen.triton.kernels.platforms.nvidia.sm120.flash_paged_fp8 import (
    flash_paged_fp8_sm120,
)
from flagmega.compiler.ops.attention.codegen.triton.kernels.platforms.nvidia.sm120.flash_paged_nvfp4 import (
    flash_paged_nvfp4_sm120,
)
from flagmega.compiler.ops.attention.codegen.triton.kernels.platforms.nvidia.sm120.gqa_decode_nvfp4 import (
    gqa_decode_nvfp4_reduce,
    gqa_decode_nvfp4_split_k,
)
from flagmega.compiler.ops.attention.codegen.triton.kernels.portable.pack_nvfp4 import store_nvfp4_kv_row

BASES = (0, 1, 31, 63, 64, 247, 255, 256, 8191, 8192, 65535, 131071, 262143, 262144)
ROWS = 146
SPLITS = 36
_PACK_PAGE = tl.constexpr(PAGE)
_PACK_HEADS = tl.constexpr(KV_HEADS)
_PACK_ROWS = tl.constexpr(ROWS)
_PACK_DIM = tl.constexpr(DIM)
_PACK_LAYERS = tl.constexpr(LAYERS)


@triton.jit
def _pack_planes(source, cache, pages, base, tokens, WHT: tl.constexpr, DECODE: tl.constexpr):
    row = tl.program_id(0)
    start = 0 if DECODE else row
    end = tokens if DECODE else row + 1
    for token in tl.range(start, end):
        pos = base + token
        page = tl.load(pages + pos // _PACK_PAGE).to(tl.int64)
        for kind in tl.static_range(2):
            for head in tl.static_range(_PACK_HEADS):
                source_row = ((token * _PACK_HEADS + head) * 2 + kind) * _PACK_DIM
                plane = cache + (page * (2 * _PACK_LAYERS) + kind) * (_PACK_ROWS * _PACK_HEADS * _PACK_DIM)
                row_in_page = pos % _PACK_PAGE * _PACK_HEADS + head
                store_nvfp4_kv_row(
                    source + source_row, plane, row_in_page, 1, _PACK_PAGE * _PACK_HEADS * 128,
                    _PACK_PAGE * _PACK_HEADS * 144, _PACK_DIM, WHT and kind == 0,
                )


def _random(shape):
    return torch.randn(shape, dtype=torch.bfloat16, device=DEVICE)


def _nvfp4_cache(k, v, wht):
    pages = torch.randperm(triton.cdiv(len(k), PAGE), dtype=torch.int32, device=DEVICE)
    cache = torch.empty((len(pages), LAYERS, 2, ROWS, KV_HEADS, DIM), dtype=torch.uint8, device=DEVICE)
    src = torch.stack((k, v), dim=2)
    kernel = _pack_planes[(len(k),)](src, cache, pages, 0, len(k), wht, False, num_warps=4, num_stages=1)
    cache[:, 1:].copy_(cache[:, :1].expand(-1, LAYERS - 1, -1, -1, -1, -1))
    return cache, pages, kernel


def _resources(**kernels):
    resources = {name: resource_use(kernel) for name, kernel in kernels.items()}
    assert all(map(spill_free, resources.values())), resources
    return resources


def verify_pack():
    results = {}
    source = _random((17, KV_HEADS, 2, DIM))
    pages = torch.tensor([1, 0], dtype=torch.int32, device=DEVICE)
    a = torch.zeros((2, LAYERS, 2, ROWS, KV_HEADS, DIM), dtype=torch.uint8, device=DEVICE)
    b = torch.empty_like(a)
    for wht in (False, True):
        a.zero_()
        b.zero_()
        prefill = _pack_planes[(17,)](source, a, pages, 247, 17, wht, False, num_warps=4, num_stages=1)
        decode = _pack_planes[(1,)](source, b, pages, 247, 17, wht, True, num_warps=4, num_stages=1)
        assert torch.equal(a, b), "Prefill and decode packing disagree across a physical page boundary"
        results[str(wht)] = _resources(prefill=prefill, decode=decode)
    return results


def _relative_l2(q, k, v, actual, length, base=0):
    # Cover all heads and positions across the context without an NxN reference allocation.
    sample = torch.linspace(0, len(q) - 1, min(len(q), 128), device=DEVICE).long()
    error = torch.zeros((), device=DEVICE)
    reference_norm = torch.zeros_like(error)
    positions = torch.arange(length, device=DEVICE)
    for head in range(KV_HEADS):
        q_heads = slice(head * GROUP, (head + 1) * GROUP)
        scores = (q[sample, q_heads].float().transpose(0, 1) @ k[:length, head].float().T) * DIM ** -0.5
        scores.masked_fill_(positions > (base + sample[:, None]), -torch.inf)
        ref = (scores.softmax(dim=-1) @ v[:length, head].float()).transpose(0, 1)
        error += (actual[sample, q_heads].float() - ref).square().sum()
        reference_norm += ref.square().sum()
    return (error / reference_norm.clamp_min(1e-30)).sqrt().item()


def _prefill_launch(q, cache, pages, slots, out, layer, gate, *, wht=False, sparse=0):
    kernel = flash_paged_nvfp4_sm120 if cache.shape[3] == ROWS else flash_paged_fp8_sm120
    options = dict(USE_WHT16=wht, SPARSE_TOP_PAGES=sparse, MAX_PAGES=len(pages)) if cache.shape[3] == ROWS else {}
    return kernel[(triton.cdiv(len(q), 8) * KV_HEADS,)](
        q, cache, pages, slots, None, None, out, len(q), layer, *STRIDES, *STRIDES,
        KV_HEADS, GROUP, PAGE, cache.shape[3], LAYERS, 64, 64, 1, LOG2_SCALE, False,
        gate, *STRIDES, num_warps=4, num_stages=1, **options,
    )


def verify_prefill(length, nvfp4, wht, nvfp4_limit):
    q = _random((length, Q_HEADS, DIM))
    k, v = (_random((length, KV_HEADS, DIM)) for _ in range(2))
    if nvfp4:
        cache, pages, pack = _nvfp4_cache(k, v, wht)
    else:
        cache, pages = make_cache(k, v, "fp8_e4m3")
        pack = None
    slots = torch.zeros(1, dtype=torch.int64, device=DEVICE)
    gate = torch.randn_like(q)
    out = torch.empty_like(q)
    gated = torch.empty_like(q)
    plain = _prefill_launch(q, cache, pages, slots, out, 0, None, wht=wht)
    fused = _prefill_launch(q, cache, pages, slots, gated, 0, gate, wht=wht)
    assert_gate(gate, out, gated)
    resources = _resources(plain=plain, gated=fused, **({"pack": pack} if pack is not None else {}))
    if not nvfp4:
        assert max(entry["shared"] for entry in resources.values()) <= 40960, resources
    error = _relative_l2(q, k, v, out, length)
    limit = nvfp4_limit if nvfp4 else 0.045
    assert error < limit, (length, nvfp4, wht, error, limit)

    def layers():
        for layer in range(LAYERS):
            _prefill_launch(q, cache, pages, slots, gated, layer, gate, wht=wht)

    milliseconds = time_twice(layers)
    flops = LAYERS * Q_HEADS * DIM * 2 * length * (length + 1)
    metrics = {"relative_l2_vs_bf16": error, "gate_bit_exact": True, "resources": resources,
               "ms": milliseconds, "tflops": [flops / (ms * 1e9) for ms in milliseconds]}
    if not nvfp4:
        metrics["timing_pass"] = max(milliseconds) <= 48
    return metrics


def verify_sparse(length, top_pages):
    # A middle page outside the fixed sinks and local window must be selected.
    q = torch.full((128, Q_HEADS, DIM), 0.5, dtype=torch.bfloat16, device=DEVICE)
    k = torch.zeros((length, KV_HEADS, DIM), dtype=torch.bfloat16, device=DEVICE)
    v = torch.zeros_like(k)
    needle = slice(18 * PAGE, 19 * PAGE)
    k[needle] = 5.0
    v[needle] = 1.0
    cache, pages, _ = _nvfp4_cache(k, v, False)
    slots = torch.full((1,), length - len(q), dtype=torch.int64, device=DEVICE)
    out = torch.empty_like(q)
    dense = torch.empty_like(q)
    kernel = _prefill_launch(q, cache, pages, slots, out, 0, None, sparse=top_pages)
    _prefill_launch(q, cache, pages, slots, dense, 0, None)
    assert torch.isfinite(out).all().item() and out.min().item() > 0.9
    torch.testing.assert_close(out, dense, atol=0.01, rtol=0.01)

    slots.fill_(32768 - len(q))
    _prefill_launch(q, cache, pages, slots, out, 0, None, sparse=top_pages)
    _prefill_launch(q, cache, pages, slots, dense, 0, None)
    assert torch.equal(out.view(torch.int16), dense.view(torch.int16)), "Sparse schedule activated at 32K"
    return {"needle_retrieved": True, "dense_through_32k": True, "resources": _resources(sparse=kernel)}


def verify_decode():
    capacity = triton.cdiv(max(BASES) + 16, PAGE) * PAGE
    k, v = (_random((capacity, KV_HEADS, DIM)) for _ in range(2))
    cache, pages, _ = _nvfp4_cache(k, v, False)
    del k, v
    q = _random((16, Q_HEADS, DIM))
    gate = torch.randn_like(q)
    out, gated, singles = (torch.empty_like(q) for _ in range(3))
    slots = torch.empty(1, dtype=torch.int64, device=DEVICE)
    m = torch.empty((SPLITS, 16, Q_HEADS), dtype=torch.float32, device=DEVICE)
    l = torch.empty_like(m)
    acc = torch.empty((*m.shape, DIM), dtype=torch.float32, device=DEVICE)

    def launch(query, target, layer, gate_ptr=None):
        width = len(query)
        split = gqa_decode_nvfp4_split_k[(SPLITS * KV_HEADS * triton.cdiv(width, 8),)](
            query, cache, pages, slots, None, None, m, l, acc, width, layer,
            *STRIDES, KV_HEADS, GROUP, PAGE, ROWS, LAYERS, 64, 64, 1, SPLITS, LOG2_SCALE, False,
            num_warps=4, num_stages=1,
        )
        reduce = gqa_decode_nvfp4_reduce[(width * Q_HEADS * 8,)](
            m, l, acc, target, width, *STRIDES, Q_HEADS, SPLITS, gate_ptr, *STRIDES, num_warps=4, num_stages=1,
        )
        return split, reduce

    for base in BASES:
        for row in range(16):
            slots.fill_(base + row)
            launch(q[row:row + 1], singles[row:row + 1], 0)
        slots.fill_(base)
        for width in range(1, 17):
            split, reduce = launch(q[:width], out[:width], 0)
            mismatches = (singles[:width].view(torch.int16) != out[:width].view(torch.int16)).count_nonzero().item()
            assert mismatches == 0, (base, width, mismatches)
            _, fused = launch(q[:width], gated[:width], 0, gate[:width])
            assert_gate(gate[:width], out[:width], gated[:width])
    resources = _resources(split=split, reduce=reduce, gated_reduce=fused)
    slots.fill_(262144)
    milliseconds = {}
    for width in range(1, 9):
        def layers(width=width):
            for layer in range(LAYERS):
                launch(q[:width], gated[:width], layer, gate[:width])

        milliseconds[width] = time_twice(layers)
    return {"bases": BASES, "widths": list(range(1, 17)), "bf16_lane_mismatches": 0,
            "gate_bit_exact": True, "resources": resources, "ms_at_256k": milliseconds,
            "timing_pass": all(max(runs) <= 4.0 for runs in milliseconds.values())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--nvfp4-rel-l2", type=float, default=0.30)
    parser.add_argument("--sparse-top-pages", type=int, default=32, choices=range(11, 129), metavar="[11,128]")
    parser.add_argument("--case", choices=("all", "pack", "fp8", "dense", "sparse", "decode"), default="all")
    args = parser.parse_args()
    torch.manual_seed(53)
    assert torch.cuda.get_device_capability() == (12, 0), "The verification target is SM120"
    torch.backends.cuda.matmul.allow_tf32 = False
    result = {"gpu": torch.cuda.get_device_name(), "pytorch": torch.__version__,
              "flagmega_revision": git_revision(Path.cwd()),
              "flagtree_revision": git_revision(Path(triton.__file__).resolve().parent),
              "boundary": "ten attention layers, CUDA graph replay, BF16 outputs"}
    checks = {
        "pack": verify_pack,
        "fp8": lambda: verify_prefill(8192, False, False, args.nvfp4_rel_l2),
        "dense": lambda: {
            f"{length}_wht16_{wht}": verify_prefill(length, True, wht, args.nvfp4_rel_l2)
            for length in (8192, 65536) for wht in (False, True)
        },
        "sparse": lambda: {length: verify_sparse(length, args.sparse_top_pages) for length in (65536, 262144)},
        "decode": verify_decode,
    }
    failures = []
    for name, check in checks.items():
        if args.case not in ("all", name):
            continue
        result[name] = check()
        if not result[name].get("timing_pass", True):
            failures.append(name)
        if args.output:
            args.output.write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps({name: result[name]}, indent=2), flush=True)
    if failures:
        raise SystemExit(f"Timing gate failed for {', '.join(failures)}")


if __name__ == "__main__":
    main()
