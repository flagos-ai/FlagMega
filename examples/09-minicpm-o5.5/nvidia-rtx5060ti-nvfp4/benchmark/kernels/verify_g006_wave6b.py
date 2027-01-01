#!/usr/bin/env python3
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Verify Wave 6B on an exclusive SM120 GPU with synthetic batch-one inputs."""

import argparse
import json
import math
import os
import subprocess
from functools import partial
from pathlib import Path

import torch
import triton
from verify_g002_wave2b import (
    DEVICE, DIM, GROUP, KV_HEADS, LAYERS, LOG2_SCALE, PAGE, Q_HEADS, STRIDES,
    git_revision, make_cache, resource_use, spill_free,
)
from verify_g003_wave3b import assert_gate
from verify_g005_wave5b import BASES, ROWS, SPLITS, _nvfp4_cache, _random, _relative_l2, verify_pack

from flagmega.compiler.ops.attention.codegen.triton.kernels.platforms.nvidia.sm120.flash_paged_fp8 import (
    flash_paged_fp8_sm120,
)
from flagmega.compiler.ops.attention.codegen.triton.kernels.platforms.nvidia.sm120.flash_paged_nvfp4 import (
    flash_paged_nvfp4_sm120,
)
from flagmega.compiler.ops.attention.codegen.triton.kernels.platforms.nvidia.sm120.gqa_decode_fp8 import (
    gqa_decode_fp8_reduce,
    gqa_decode_fp8_select_pages,
    gqa_decode_fp8_sparse_split_k,
    gqa_decode_fp8_split_k,
)
from flagmega.compiler.ops.attention.codegen.triton.kernels.platforms.nvidia.sm120.gqa_decode_nvfp4 import (
    gqa_decode_nvfp4_reduce,
    gqa_decode_nvfp4_split_k,
)

FLASH_TOP = 32
DECODE_TOP = 48
SPARSE_SPLITS = 12
WIDTHS = tuple(range(1, 17))
CONTEXTS = (65536, 262144)
CUTOFF = 32768
OPTS = dict(num_warps=4, num_stages=1)


def bits(a, b):
    return (a.view(torch.int16) != b.view(torch.int16)).count_nonzero().item()


def resource_report(kernels):
    return {name: resource_use(kernel) for name, kernel in kernels.items()}


class PagedInputs:
    def __init__(self, cache, pages, ragged=True):
        self.cache, self.pages = cache, pages
        self.ragged = ragged
        self.slots = torch.empty(1, dtype=torch.int64, device=DEVICE)
        self.offsets = torch.zeros(2, dtype=torch.int32, device=DEVICE)
        self.lengths = torch.empty(1, dtype=torch.int32, device=DEVICE)

    def position(self, base, width):
        self.slots.fill_(base)
        self.offsets[1:].fill_(width)
        self.lengths.fill_(base + width)

    @property
    def args(self):
        return self.cache, self.pages, self.slots, self.offsets, self.lengths

    @property
    def layout(self):
        return KV_HEADS, GROUP, PAGE, self.cache.shape[3], LAYERS


def flash(inputs, q, out, layer=0, gate=None, *, top=0, wht=False):
    nvfp4 = inputs.cache.shape[3] == ROWS
    kernel = flash_paged_nvfp4_sm120 if nvfp4 else flash_paged_fp8_sm120
    options = dict(SPARSE_TOP_PAGES=top, MAX_PAGES=len(inputs.pages))
    if nvfp4:
        options["USE_WHT16"] = wht
    bm = 32 if nvfp4 else 64
    return kernel[(triton.cdiv(len(q), bm // GROUP) * KV_HEADS,)](
        q, *inputs.args, out, len(q), layer, *STRIDES, *STRIDES, *inputs.layout, bm, 64, 1,
        LOG2_SCALE, inputs.ragged, gate, *STRIDES, **options, **OPTS,
    )


class Decode:
    def __init__(self, inputs, *, top=0, wht=False):
        self.inputs = inputs
        self.top, self.wht = top, wht
        self.nvfp4 = inputs.cache.shape[3] == ROWS
        self.m = torch.empty((SPLITS, 16, Q_HEADS), device=DEVICE)
        self.l = torch.empty_like(self.m)
        self.acc = torch.empty((*self.m.shape, DIM), device=DEVICE)
        self.selected = torch.empty((16, KV_HEADS, DECODE_TOP), dtype=torch.int32, device=DEVICE)

    def __call__(self, q, out, layer=0, gate=None):
        inputs, width = self.inputs, len(q)
        common = *STRIDES, *inputs.layout
        partial = self.m, self.l, self.acc
        split = gqa_decode_nvfp4_split_k if self.nvfp4 else gqa_decode_fp8_split_k
        reduce = gqa_decode_nvfp4_reduce if self.nvfp4 else gqa_decode_fp8_reduce
        options = dict(USE_WHT16=self.wht) if self.nvfp4 else dict(SPARSE_DECODE_TOP_PAGES=self.top)
        bm = 32 if self.wht else 64
        kernels = {"split": split[(SPLITS * KV_HEADS * triton.cdiv(width, bm // GROUP),)](
            q, *inputs.args, *partial, width, layer, *common, bm, 64, 1, SPLITS, LOG2_SCALE,
            inputs.ragged, **options, **OPTS,
        )}
        reduce_options = {}
        if self.top:
            kernels["select"] = gqa_decode_fp8_select_pages[(width * KV_HEADS,)](
                q, *inputs.args, self.selected, width, layer, *common, inputs.ragged,
                self.top, len(inputs.pages), **OPTS,
            )
            kernels["sparse_split"] = gqa_decode_fp8_sparse_split_k[(width * KV_HEADS * SPARSE_SPLITS,)](
                q, *inputs.args, self.selected, *partial, width, layer, *common, 16, 64, 1,
                SPARSE_SPLITS, LOG2_SCALE, inputs.ragged, self.top, **OPTS,
            )
            reduce_options = dict(
                slots=inputs.slots, offsets=inputs.offsets, lengths=inputs.lengths,
                IS_RAGGED=inputs.ragged, SPARSE_SPLITS=SPARSE_SPLITS,
            )
        kernels["reduce"] = reduce[(width * Q_HEADS * 8,)](
            *partial, out, width, *STRIDES, Q_HEADS, SPLITS, gate, *STRIDES, **reduce_options, **OPTS,
        )
        return kernels


def layer_timings(launch):
    def layers():
        for layer in range(LAYERS):
            launch(layer)

    # A single graph captures the full boundary, so long prefills can be timed
    # without enqueueing several minutes of warmup and replay.
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        layers()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            layers()
        graph.replay()
        timings = []
        for _ in range(2):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            graph.replay()
            end.record()
            end.synchronize()
            timings.append(start.elapsed_time(end))
    return timings


def dense_flash(nvfp4=False, wht=False):
    length = 8192
    q = _random((length, Q_HEADS, DIM))
    k, v = (_random((length, KV_HEADS, DIM)) for _ in range(2))
    cache, pages = _nvfp4_cache(k, v, wht)[:2] if nvfp4 else make_cache(k, v, "fp8_e4m3")
    inputs = PagedInputs(cache, pages)
    inputs.position(0, length)
    gate = torch.randn_like(q)
    out, gated = torch.empty_like(q), torch.empty_like(q)
    plain = flash(inputs, q, out, wht=wht)
    fused = flash(inputs, q, gated, gate=gate, wht=wht)
    assert_gate(gate, out, gated)
    rel_l2 = _relative_l2(q, k, v, out, length)
    times = layer_timings(lambda layer: flash(inputs, q, gated, layer, gate, wht=wht))
    flops = LAYERS * Q_HEADS * DIM * 2 * length * (length + 1)
    return dict(
        rel_l2=rel_l2, gate_bit_exact=True, wht16=wht, ms=times,
        tflops=[flops / (ms * 1e9) for ms in times], resources=resource_report(dict(plain=plain, gated=fused)),
    )


def needle_inputs(length):
    k = torch.zeros((length, KV_HEADS, DIM), dtype=torch.bfloat16, device=DEVICE)
    v = torch.zeros_like(k)
    needle = slice(18 * PAGE, 19 * PAGE)
    k[needle] = 5
    v[needle] = 1
    return PagedInputs(*make_cache(k, v, "fp8_e4m3"))


def sparse_flash(length):
    inputs = needle_inputs(length)
    q = torch.full((128, Q_HEADS, DIM), 0.5, dtype=torch.bfloat16, device=DEVICE)
    out, dense = torch.empty_like(q), torch.empty_like(q)
    inputs.position(length - len(q), len(q))
    plain = flash(inputs, q, out, top=FLASH_TOP)
    flash(inputs, q, dense)
    needle_min = out.min().item()
    needle_error = (out - dense).abs().max().item()
    del inputs
    k, v = (_random((length, KV_HEADS, DIM)) for _ in range(2))
    inputs = PagedInputs(*make_cache(k, v, "fp8_e4m3"))
    del k, v
    q.normal_()
    inputs.position(CUTOFF - len(q), len(q))
    flash(inputs, q, out, top=FLASH_TOP)
    flash(inputs, q, dense)
    cutoff_bits = bits(out, dense)
    q = _random((length, Q_HEADS, DIM))
    out, gate = torch.empty_like(q), torch.randn_like(q)
    inputs.position(0, length)
    kernel = flash(inputs, q, out, gate=gate, top=FLASH_TOP)
    times = layer_timings(lambda layer: flash(inputs, q, out, layer, gate, top=FLASH_TOP))
    return dict(
        needle_retrieved=needle_min > 0.9 and needle_error < 0.01,
        needle_min=needle_min, needle_max_abs_error=needle_error,
        dense_through_32k=cutoff_bits == 0, cutoff_bf16_lane_mismatches=cutoff_bits,
        ms=times, resources=resource_report(dict(plain=plain, gated=kernel)),
    )


def decode_needle(length):
    inputs = needle_inputs(length)
    dense, sparse = Decode(inputs), Decode(inputs, top=DECODE_TOP)
    q = torch.full((16, Q_HEADS, DIM), 0.5, dtype=torch.bfloat16, device=DEVICE)
    out, ref = torch.empty_like(q), torch.empty_like(q)
    inputs.position(length - len(q), len(q))
    sparse(q, out)
    dense(q, ref)
    minimum = out.min().item()
    error = (out - ref).abs().max().item()
    return dict(needle_retrieved=minimum > 0.9 and error < 0.01, needle_min=minimum, max_abs_error=error)


def decode_checks(nvfp4=False):
    capacity = triton.cdiv(max(BASES) + 16, PAGE) * PAGE
    k, v = (_random((capacity, KV_HEADS, DIM)) for _ in range(2))
    modes = (("dense", 0, False), ("wht16", 0, True)) if nvfp4 else (("dense", 0, False), ("sparse", DECODE_TOP, False))
    result = {}
    values_without_wht = None
    for name, top, wht in modes:
        cache, pages = _nvfp4_cache(k, v, wht)[:2] if nvfp4 else make_cache(k, v, "fp8_e4m3")
        if nvfp4 and not wht:
            values_without_wht = cache[pages[:2].long(), 0, 1].clone()
        if wht:
            # Only the payload and scale rows are initialized by the packer.
            value_bytes = PAGE * KV_HEADS * (128 + 16 + 2)
            assert torch.equal(
                values_without_wht.flatten(1)[:, :value_bytes],
                cache[pages[:2].long(), 0, 1].flatten(1)[:, :value_bytes],
            ), "WHT16 changed packed V"
        inputs = PagedInputs(cache, pages)
        decode = Decode(inputs, top=top, wht=wht)
        q = _random((16, Q_HEADS, DIM))
        gate = torch.randn_like(q)
        single, out, gated = (torch.empty_like(q) for _ in range(3))
        matrix = {}
        selection_mismatches = 0
        selected = torch.empty_like(decode.selected)
        for base in (*BASES, CUTOFF - 1) if top else BASES:
            for row in range(len(q)):
                inputs.position(base + row, 1)
                decode(q[row:row + 1], single[row:row + 1])
                if top:
                    selected[row].copy_(decode.selected[0])
            matrix[base] = {}
            for width in WIDTHS:
                inputs.position(base, width)
                plain = decode(q[:width], out[:width])
                matrix[base][width] = bits(out[:width], single[:width])
                count = max(0, min(width, base + width - CUTOFF))
                if top and count:
                    active = slice(width - count, width)
                    selection_mismatches += (decode.selected[active] != selected[active]).count_nonzero().item()
            fused = decode(q, gated, gate=gate)
            assert_gate(gate, out, gated)
        resources = resource_report({**plain, "gated_reduce": fused["reduce"]})
        timing = {}
        for width in range(1, 9):
            inputs.position(262144 - width, width)
            timing[width] = layer_timings(partial(decode, q[:width], gated[:width], gate=gate[:width]))
        crossing = matrix.pop(CUTOFF - 1, None)
        metrics = dict(
            bases=BASES, widths=WIDTHS, bf16_lane_mismatches=sum(sum(row.values()) for row in matrix.values()),
            mismatches_by_base_and_width=matrix, selected_page_mismatches=selection_mismatches,
            gate_bit_exact=True, resources=resources, ms_at_256k=timing,
        )
        if crossing is not None:
            metrics["cutoff_crossing_mismatches_by_width"] = crossing
        if wht:
            metrics["packed_v_bit_exact"] = True
        if nvfp4:
            inputs.position(8192 - len(q), len(q))
            decode(q, out)
            metrics["rel_l2_at_8k"] = _relative_l2(q, k, v, out, 8192, 8192 - len(q))
        result[name] = metrics
        print(name, {key: value for key, value in metrics.items() if key != "mismatches_by_base_and_width"}, flush=True)
        del decode, inputs, cache
    return result


def kernel_resources(node):
    if isinstance(node, dict):
        if "spill_load_bytes" in node:
            yield node
        else:
            for value in node.values():
                yield from kernel_resources(value)


def numerical_failures(result):
    failures = []
    if "flash_fp8_dense" in result and result["flash_fp8_dense"]["rel_l2"] >= 0.04:
        failures.append("dense FP8 prefill relative L2")
    if "flash_nvfp4" in result and result["flash_nvfp4"]["True"]["rel_l2"] >= 0.12:
        failures.append("WHT16 NVFP4 prefill relative L2")
    for case in ("flash_fp8_sparse", "decode_fp8_needle"):
        for length, record in result.get(case, {}).items():
            if not record["needle_retrieved"] or not record.get("dense_through_32k", True):
                failures.append(f"{case} context {length}")
    for case in ("decode_fp8", "decode_nvfp4"):
        for mode, record in result.get(case, {}).items():
            crossing = record.get("cutoff_crossing_mismatches_by_width", {})
            if record["bf16_lane_mismatches"] or record["selected_page_mismatches"] or any(crossing.values()):
                failures.append(f"{case} {mode} width invariance")
    if any(not spill_free(record) for record in kernel_resources(result)):
        failures.append("kernel stack, local memory or spills")
    return failures


def timing_targets(result):
    targets = {}
    if "flash_fp8_dense" in result:
        targets["flash_fp8_dense_8k"] = (result["flash_fp8_dense"]["ms"], 45.0)
    if "flash_fp8_sparse" in result:
        targets["flash_fp8_sparse_256k"] = (result["flash_fp8_sparse"][262144]["ms"], 2500.0)
    if "decode_fp8" in result:
        samples = result["decode_fp8"]["sparse"]["ms_at_256k"]
        targets["decode_fp8_sparse_256k_t1"] = (samples[1], 1.0)
        targets["decode_fp8_sparse_256k_t4"] = (samples[4], 2.0)
    return {name: dict(limit_ms=limit, met=all(math.isfinite(x) and x <= limit for x in samples))
            for name, (samples, limit) in targets.items()}



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    cases = {
        "pack": verify_pack,
        "flash_fp8_dense": dense_flash,
        "flash_fp8_sparse": lambda: {n: sparse_flash(n) for n in CONTEXTS},
        "decode_fp8": lambda: decode_checks(),
        "decode_fp8_needle": lambda: {n: decode_needle(n) for n in CONTEXTS},
        "flash_nvfp4": lambda: {str(wht): dense_flash(True, wht) for wht in (False, True)},
        "decode_nvfp4": lambda: decode_checks(True),
    }
    parser.add_argument("--case", choices=cases, action="append")
    args = parser.parse_args()
    assert torch.cuda.get_device_capability() == (12, 0)
    assert torch.cuda.device_count() == 1
    torch.backends.cuda.matmul.allow_tf32 = False
    result = dict(
        gpu=torch.cuda.get_device_name(), target="nvidia-sm120", pytorch=torch.__version__,
        driver=subprocess.check_output(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                                       text=True).strip(),
        cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
        flagmega_revision=git_revision(Path.cwd()),
        flagtree_revision=git_revision(Path(triton.__file__).resolve().parent),
        boundary="ten gated attention layers (including split, selection and reduction), CUDA graph replay",
        seed=53, page_size=PAGE, fp8_prefill_top_pages=FLASH_TOP, fp8_decode_top_pages=DECODE_TOP,
    )
    for name in args.case or cases:
        torch.manual_seed(53)
        result[name] = cases[name]()
        result["numerical_failures"] = numerical_failures(result)
        result["timing_targets"] = timing_targets(result)
        payload = json.dumps(result, indent=2, allow_nan=False) + "\n"
        pending = args.output.with_suffix(".tmp")
        pending.write_text(payload)
        pending.replace(args.output)
        print(name, "recorded", flush=True)
    if result["numerical_failures"]:
        raise SystemExit("Verification failed: " + ", ".join(result["numerical_failures"]))


if __name__ == "__main__":
    main()
