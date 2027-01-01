#!/usr/bin/env python3
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""SM120 Wave 8B resource and numerical verification."""

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
from dataclasses import replace
from functools import partial
from pathlib import Path

import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.backends.nvidia.compiler import get_ptxas
from triton.compiler import ASTSource

from flagmega.compiler.ops.attention.codegen.triton.kernels.platforms.nvidia.sm120.flash_paged_fp8 import (
    flash_paged_fp8_sm120,
)
from flagmega.compiler.ops.attention.codegen.triton.kernels.platforms.nvidia.sm120.verify_state import _commit_scan
from flagmega.compiler.ops.attention.codegen.triton.kernels.platforms.nvidia.sm120.gqa_decode_fp8 import (
    gqa_decode_fp8_build_union_pages,
    gqa_decode_fp8_reduce,
    gqa_decode_fp8_select_pages,
    gqa_decode_fp8_sparse_split_k,
    gqa_decode_fp8_split_k,
)
from flagmega.compiler.ops.moe.codegen.triton.kernels.platforms.nvidia.sm120.nvfp4_moe_compact import (
    compact_down_fp4,
    compact_gate_up_swiglu_fp4,
)
from flagmega.compiler.ops.recurrent.codegen.triton.kernels.platforms.nvidia.sm120.gdn_chunked_wy import (
    sm120_verify_scan_head,
)
from flagmega.ir.schemas.states.speculative_verify import VERIFY_TRACE_LAYOUT

DECODE = dict(Q_STRIDE_T=4096, Q_STRIDE_H=256, Q_STRIDE_D=1, KV_HEADS=2, G=8,
              PAGE_SIZE=256, STORAGE_ROWS=258, LAYERS=10, SCALE_LOG2=0.0625 * 1.4426950408889634,
              IS_RAGGED=False)
REDUCE = dict(O_STRIDE_T=4096, O_STRIDE_H=256, O_STRIDE_D=1, Q_HEADS=16, SPLITS=36)
GDN = dict(HEADS=32, KEY_HEADS=16, QKV_STRIDE=8192, QKV_DTYPE=tl.bfloat16, GATE_DTYPE=tl.bfloat16,
           OUT_DTYPE=tl.bfloat16, TILED=False, ADD_EPSILON=False, ROUND_QK=False, ROUND_BETA=True,
           ROUND_CORE=False, SIGMOID_GATE=False, EPSILON=1e-6, QK_EPSILON=1e-12, TRACE_TOKENS=16)
GATE = dict(GATE_OFF=0, UP_OFF=589952, N=512, K=2048, BM=16, BK=256, ACT_PRE_SCALE=16.0)
DOWN = dict(DOWN_OFF=1179904, TOP_K=8, N=2048, K=512, BM=16, BK=256, ACT_PRE_SCALE=16.0)
GATE_SCHEDULE = (32, 3)
DOWN_SCHEDULE = (64, 2, 6)


def _compile(kernel, types, constants, warps, stages, directory, name, *, maxnreg=None):
    missing = set(kernel.arg_names) - set(types) - set(constants)
    constants = {**constants, **{param.name: param.default for param in kernel.params
                                 if param.name in missing and param.has_default}}
    signature = {key: types[key] if key in types else "constexpr" for key in kernel.arg_names}
    attrs = {(kernel.arg_names.index(key),): [["tt.divisibility", 16]]
             for key, dtype in types.items() if dtype.startswith("*")}
    options = dict(num_warps=warps, num_stages=stages)
    if maxnreg is not None:
        options["maxnreg"] = maxnreg
    compiled = triton.compile(ASTSource(kernel, signature, constants, attrs),
                              target=GPUTarget("cuda", 120, 32),
                              options=options)
    ptx, cubin = directory / f"{name}.ptx", directory / f"{name}.cubin"
    ptx.write_text(compiled.asm["ptx"])
    ptx_text = compiled.asm["ptx"]
    if not re.search(r"^\.target sm_120a\b", ptx_text, re.MULTILINE):
        raise RuntimeError(f"{name} did not emit SM120a PTX")
    ptxas = subprocess.run([get_ptxas(120).path, "-v", "-arch=sm_120a", str(ptx), "-o", str(cubin)],
                           check=False, text=True, capture_output=True)
    if ptxas.returncode:
        raise RuntimeError(ptxas.stderr)
    dump = subprocess.check_output(["cuobjdump", "-res-usage", str(cubin)], text=True)
    usage = {key: int(re.search(rf"\b{key}:(\d+)", dump)[1]) for key in ("REG", "SHARED", "STACK", "LOCAL")}
    usage["SMEM"] = int(compiled.metadata.shared)
    usage["spill_bytes"] = sum(map(int, re.findall(r"(\d+) bytes spill (?:stores|loads)", ptxas.stderr)))
    usage["fp32_fp8_mma"] = len(re.findall(r"mma\.sync[^;\n]*\.f32\.e4m3\.e4m3\.f32", ptx_text))
    usage["streaming_v4"] = ptx_text.count("st.global.cs.v4.f32")
    print(json.dumps({"kernel": name, **usage, "ptxas": ptxas.stderr.strip(), "cuobjdump": dump.strip()}), flush=True)
    return usage


def _types(names, kind):
    return dict.fromkeys(names.split(), kind)


def _offline(directory):
    failures = []

    def audit(kernel, types, params, name, *, warps=4, stages=1, registers=255, shared=None,
              mandatory=True, maxnreg=None, ptx_feature=None):
        usage = _compile(kernel, types, params, warps, stages, directory, name, maxnreg=maxnreg)
        if (usage["STACK"] or usage["LOCAL"] or usage["spill_bytes"] or usage["REG"] > registers
                or (shared is not None and usage["SMEM"] > shared) or (ptx_feature and usage[ptx_feature] == 0)):
            if mandatory:
                failures.append(name)
            else:
                print(json.dumps(dict(rejected_schedule=name)), flush=True)

    partials = _types("partial_m partial_l partial_acc", "*fp32")
    metadata = dict(slots="*i64", offsets="*i32", lengths="*i32", tokens="i32")
    inputs = dict(q_ptr="*bf16", cache="*u8", pages="*i32", layer="i32") | metadata
    union = dict(union_pages="*i32", union_tok_mask="*u8", union_ranks="*u8", union_count="*i32")
    select_types = inputs | dict(selected_pages="*i32")
    geometry = dict(DECODE, BM=64, BN=64, STAGES=1, IS_RAGGED=True)
    select_params = {key: value for key, value in dict(DECODE, IS_RAGGED=True).items() if key != "SCALE_LOG2"}
    for tree in (False, True):
        for top in (0, 32):
            for warps in (4, 8):
                audit(gqa_decode_fp8_split_k, inputs | partials,
                      dict(geometry, SPLITS=36, SPARSE_DECODE_TOP_PAGES=top, TREE_VERIFY_ENABLED=tree),
                      f"dense_tree{int(tree)}_top{top}_w{warps}", warps=warps, shared=45056,
                      ptx_feature="fp32_fp8_mma")
        audit(gqa_decode_fp8_split_k, inputs | partials | union | dict(selected_pages="*i32"),
              dict(geometry, SPLITS=36, SPARSE_DECODE_TOP_PAGES=32, TREE_VERIFY_ENABLED=tree),
              f"dense_tree{int(tree)}_with_union", warps=8, shared=45056, ptx_feature="fp32_fp8_mma")
        audit(gqa_decode_fp8_select_pages, select_types,
              dict(select_params, SPARSE_DECODE_TOP_PAGES=32, MAX_PAGES=1025, TREE_VERIFY_ENABLED=tree),
              f"select_tree{int(tree)}")
        audit(gqa_decode_fp8_build_union_pages, metadata | union | dict(selected_pages="*i32"),
              dict(KV_HEADS=2, IS_RAGGED=True, TREE_VERIFY_ENABLED=tree), f"union_tree{int(tree)}", shared=45056)
        for bm in (16, 64):
            audit(gqa_decode_fp8_sparse_split_k, select_types | partials | (union if bm == 64 else {}),
                  dict(geometry, BM=bm, SPLITS=12, SPARSE_DECODE_TOP_PAGES=32, TREE_VERIFY_ENABLED=tree),
                  f"sparse_bm{bm}_tree{int(tree)}", warps=8 if bm == 64 else 4, shared=45056)
        for sparse_splits in (0, 12):
            audit(gqa_decode_fp8_reduce, partials | metadata | dict(out="*bf16", gate_ptr="*bf16"),
                  dict(REDUCE, GATE_STRIDE_T=4096, GATE_STRIDE_H=256, SPARSE_SPLITS=sparse_splits,
                       TREE_VERIFY_ENABLED=tree, IS_RAGGED=True), f"reduce_tree{int(tree)}_sparse{sparse_splits}")
    for top in (0, 32):
        audit(flash_paged_fp8_sm120, inputs | dict(out="*bf16"),
              dict(geometry, O_STRIDE_T=4096, O_STRIDE_H=256, O_STRIDE_D=1, SPARSE_TOP_PAGES=top, MAX_PAGES=1025),
              f"prefill_top{top}")

    gdn_types = _types("qkv_ptr z_ptr b_ptr a_ptr a_log_ptr dt_bias_ptr norm_w_ptr output_ptr", "*bf16")
    gdn_types |= _types("state_in_ptr trace_k_ptr trace_delta_ptr trace_decay_ptr", "*fp32") | dict(tokens="i32")
    for lazy in (False, True):
        for trace_tokens in (8, 16):
            audit(sm120_verify_scan_head, gdn_types,
                  dict(GDN, LAZY_GDN=lazy, TREE_METADATA=True, TRACE_TOKENS=trace_tokens),
                  f"scan_lazy{int(lazy)}_trace{trace_tokens}", warps=8, ptx_feature="streaming_v4")

    gate_types = _types("Offsets SortedTokens UniqueCount", "*i32") | dict(ExpertBases="*i64", tokens="i32")
    gate_types |= _types("ACodes AScales ActOut ActScales", "*u8") | dict(AGlobals="*fp32")
    down_types = _types("Offsets SortedTokens SortedRoutes UniqueCount", "*i32") | dict(ExpertBases="*i64")
    down_types |= _types("ActCodes ActScales", "*u8") | dict(PartsOut="*bf16", tokens="i32")
    for tier in (0, 1):
        for bn in (32, 64):
            for stages in (2, 3):
                selected = (bn, stages) == GATE_SCHEDULE
                audit(compact_gate_up_swiglu_fp4, gate_types,
                      dict(GATE, BN=bn, STAGES=stages, TIER=tier, FORCE_MMA=True),
                      f"gate_bn{bn}_s{stages}_tier{tier}", stages=stages, registers=128, shared=24576,
                      mandatory=selected, maxnreg=128 if selected else None)
        for bn in (64, 128):
            for stages in (2, 3):
                selected = (bn, stages) == DOWN_SCHEDULE[:2]
                audit(compact_down_fp4, down_types, dict(DOWN, ActGlobals=None, BN=bn, STAGES=stages, TIER=tier),
                      f"down_bn{bn}_s{stages}_tier{tier}", stages=stages, registers=128, shared=24576,
                      mandatory=selected, maxnreg=128 if selected else None)
    if failures:
        raise SystemExit(f"SM120 resource gate failed for {', '.join(failures)}")


def _check_exact(torch, name, candidate, reference):
    bits = torch.int16 if candidate.element_size() == 2 else torch.int32
    mismatches = (candidate.view(bits) != reference.view(bits)).count_nonzero().item()
    difference = (candidate.float() - reference.float()).abs().max().item()
    print(json.dumps(dict(check=name, mismatches=mismatches, max_abs_diff=difference)), flush=True)
    return mismatches == 0 and difference == 0


def _time_pair(torch, name, candidate, baseline, *, count=100, ratio=None, limit=None, prepare=None):
    measurements = {"candidate_ms": [], "baseline_ms": []}
    for run in range(2):
        pair = (("baseline_ms", baseline), ("candidate_ms", candidate))
        for label, launch in (pair if run == 0 else reversed(pair)):
            if prepare is None:
                launch()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    for _ in range(count):
                        launch()
                graph.replay()
                begin = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                begin.record()
                graph.replay()
                end.record()
                end.synchronize()
                elapsed = begin.elapsed_time(end) / count
            else:
                prepare()
                launch()
                events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                          for _ in range(count)]
                for begin, end in events:
                    prepare()
                    begin.record()
                    launch()
                    end.record()
                events[-1][1].synchronize()
                elapsed = sum(begin.elapsed_time(end) for begin, end in events) / count
            measurements[label].append(elapsed)
    speedups = [base / new for base, new in zip(measurements["baseline_ms"], measurements["candidate_ms"], strict=True)]
    print(json.dumps(dict(check=name, speedup=speedups, **measurements)), flush=True)
    faster = min(speedups) > 1.0 if ratio is None else min(speedups) >= ratio
    return faster and (limit is None or max(measurements["candidate_ms"]) <= limit)


def _kv_cache(torch, capacity):
    allocated = triton.cdiv(capacity, 256)
    planes = torch.zeros((allocated, 2, DECODE["STORAGE_ROWS"], 512), device="cuda", dtype=torch.uint8)
    for chunk in planes.split(64):
        data = chunk[:, :, :256]
        codes = torch.randn(data.shape, device="cuda").mul_(3).clamp_(-15, 15).to(torch.float8_e4m3fn)
        data.copy_(codes.view(torch.uint8))
    scales = planes[:, :, 256:258].view(torch.float16)
    scales.copy_(torch.rand(scales.shape, device="cuda").mul_(0.03).add_(0.04))
    return planes, torch.arange(allocated, device="cuda", dtype=torch.int32)


def _decode_data(torch, width):
    partials = tuple(torch.empty((36, width, 16, *dims), device="cuda", dtype=torch.float32)
                     for dims in ((), (), (256,)))
    return partials, torch.empty((width, 16, 256), device="cuda", dtype=torch.bfloat16)


def _attention_dense(q, cache, pages, metadata, partials, out, tree, warps):
    slots, offsets, lengths = metadata
    size = q.shape[0]
    params = dict(DECODE, LAYERS=1)
    gqa_decode_fp8_split_k[(triton.cdiv(size, 8) * 72,)](
        q, cache, pages, *metadata, *partials, size, 0, **params, BM=64, BN=64, STAGES=1, SPLITS=36,
        TREE_VERIFY_ENABLED=tree, num_warps=warps, num_stages=1,
    )
    gqa_decode_fp8_reduce[(size * 128,)](
        *partials, out, size, **REDUCE, slots=slots, offsets=offsets, lengths=lengths,
        TREE_VERIFY_ENABLED=tree, num_warps=4,
    )


def _tree_path(parents, slot):
    reverse_path = [slot]
    while slot:
        slot = (parents >> (4 * slot)) & 15
        reverse_path.append(slot)
    return reverse_path[::-1]


def _check_tree_attention(torch, warps):
    cache, table = _kv_cache(torch, 2176)
    scratch = cache.clone()
    offsets = torch.zeros(2, device="cuda", dtype=torch.int32)
    plain_slots = torch.empty(1, device="cuda", dtype=torch.int64)
    plain_meta = (plain_slots, offsets, offsets)
    serial_partials, serial = _decode_data(torch, 1)
    verified = True
    for width in range(1, 17):
        parents = 0xA988754345032100
        paths = [_tree_path(parents, slot) for slot in range(width)]
        q = torch.randn((width, 16, 256), device="cuda", dtype=torch.bfloat16)
        partials, out = _decode_data(torch, width)
        reference = torch.empty_like(out)
        for alignment in range(64):
            if alignment + width > 64:
                continue
            base = 2048 + alignment
            lengths = torch.tensor((base, 0x54524545, parents & 0xFFFFFFFF, parents >> 32, 0, 0, 0, 0),
                                   device="cuda", dtype=torch.uint32).view(torch.int32)
            _attention_dense(q, cache, table, (plain_slots, offsets, lengths), partials, out, True, warps)
            page, offset = divmod(base, 256)
            for slot, path in enumerate(paths):
                for position, node in enumerate(path):
                    scratch[page, :, offset + position].copy_(cache[page, :, offset + node])
                    scratch[page, :, 256:].view(torch.float16).view(2, -1)[:, (offset + position) * 2:
                                                                           (offset + position + 1) * 2].copy_(
                        cache[page, :, 256:].view(torch.float16).view(2, -1)[:, (offset + node) * 2:
                                                                               (offset + node + 1) * 2],
                    )
                plain_slots.fill_(base + len(path) - 1)
                _attention_dense(q[slot:slot + 1], scratch, table, plain_meta, serial_partials, serial, False, warps)
                reference[slot:slot + 1].copy_(serial)
            verified &= _check_exact(torch, f"tree {warps} warps W{width} base%64={alignment}", out, reference)
    return verified


def _sparse_calls(torch, q, cache, table, base):
    width = q.shape[0]
    selected = torch.empty((width, 2, 32), device="cuda", dtype=torch.int32)
    schedule = (
        torch.empty((2, 256), device="cuda", dtype=torch.int32),
        torch.empty((2, 256), device="cuda", dtype=torch.uint16),
        torch.empty((2, 256), device="cuda", dtype=torch.uint16),
        torch.empty(2, device="cuda", dtype=torch.int32),
    )
    params = dict(DECODE, LAYERS=1)
    select_params = {key: value for key, value in params.items() if key != "SCALE_LOG2"}
    offsets = torch.zeros(2, device="cuda", dtype=torch.int32)
    slots = torch.tensor([base], device="cuda", dtype=torch.int64)
    metadata = (slots, offsets, offsets)
    partials, out = _decode_data(torch, width)

    def select():
        gqa_decode_fp8_select_pages[(width * 2,)](
            q, cache, table, *metadata, selected, width, 0, **select_params,
            SPARSE_DECODE_TOP_PAGES=32, MAX_PAGES=table.numel(), num_warps=4,
        )

    def build():
        gqa_decode_fp8_build_union_pages[(2,)](*metadata, selected, *schedule, width, 2, False, num_warps=4)

    def split(packed):
        bm, warps = (64, 8) if packed else (16, 4)
        extra = dict(zip(("union_pages", "union_tok_mask", "union_ranks", "union_count"), schedule, strict=True))
        gqa_decode_fp8_sparse_split_k[((1 if packed else width) * 24,)](
            q, cache, table, *metadata, selected, *partials, width, 0, **params,
            BM=bm, BN=64, STAGES=1, SPLITS=12, SPARSE_DECODE_TOP_PAGES=32, num_warps=warps, num_stages=1,
            **(extra if packed else {}),
        )

    def full(packed):
        select()
        if packed:
            build()
        split(packed)
        gqa_decode_fp8_reduce[(width * 128,)](
            *partials, out, width, **REDUCE, slots=slots, offsets=offsets, lengths=offsets, SPARSE_SPLITS=12,
            num_warps=4,
        )

    return full, split, out, selected, schedule


def _check_sparse(torch):
    passed = True
    for context in (65536, 262144):
        cache, table = _kv_cache(torch, context + 8)
        for width in (1, 4, 5, 6, 7, 8):
            for coherent in (False, True):
                base = context if coherent else context - 4
                q = torch.randn((1 if coherent else width, 16, 256), device="cuda", dtype=torch.bfloat16)
                q = q.expand(width, -1, -1).contiguous()
                full, split, out, selected, schedule = _sparse_calls(torch, q, cache, table, base)
                full(True)
                result = out.clone()
                pages, masks, ranks, counts = (tensor.tolist() for tensor in schedule)
                lists = selected.tolist()
                for head, count in enumerate(counts):
                    expected_pages = sorted({page for row in lists for page in row[head]})
                    passed &= count == len(expected_pages) and pages[head][:count] == expected_pages
                    for entry, page in enumerate(expected_pages):
                        entries = [(t, row[head].index(page)) for t, row in enumerate(lists) if page in row[head]]
                        passed &= masks[head][entry] == sum(1 << t for t, _ in entries)
                        passed &= ranks[head][entry] == sum((rank % 3) << (2 * t) for t, rank in entries)
                for token in range(width):
                    serial, _, reference, serial_selected, _ = _sparse_calls(
                        torch, q[token:token + 1], cache, table, base + token,
                    )
                    serial(False)
                    passed &= torch.equal(selected[token:token + 1], serial_selected)
                    passed &= _check_exact(torch, f"sparse P{context} W{width} coherent={coherent} token={token}",
                                           result[token:token + 1], reference)
                if not passed:
                    continue
                if width >= 5 and coherent:
                    passed &= _time_pair(torch, f"sparse split P{context} W{width}",
                                         partial(split, True), partial(split, False), ratio=2.5)
                    _time_pair(torch, f"sparse select through reduce P{context} W{width}",
                               partial(full, True), partial(full, False))
        del cache
    return passed


@triton.jit
def _eager_scan(state, key, delta, decay, keep, path, TRACE_TOKENS: tl.constexpr):
    _commit_scan(state, key, delta, decay, tl.program_id(0), keep, TRACE_TOKENS, path)


def _gdn_metadata(torch, layers, trace_tokens):
    conv_elements = layers * trace_tokens * 8192
    records = layers * trace_tokens * 32
    alignment = triton.next_power_of_2(conv_elements)
    storage = torch.empty(alignment + 2 * conv_elements + 2 * records + 8, device="cuda", dtype=torch.float32)
    shift = (-storage.data_ptr() // 4) % alignment
    decay_base = shift + 2 * conv_elements
    decay = storage[decay_base:decay_base + records].view(layers, trace_tokens, 32)
    markers = storage[decay_base + records:decay_base + 2 * records].view_as(decay)
    meta = storage[decay_base + 2 * records:decay_base + 2 * records + 8].view(torch.int32)
    return decay, markers, meta


def _gdn_case(torch, width, path, keep):
    trace_tokens = GDN["TRACE_TOKENS"]
    layers = VERIFY_TRACE_LAYOUT["gdn_trace_decay"][0][0]
    heads = GDN["HEADS"]
    first_layer, last_layer = 0, layers - 1
    decay, markers, meta = _gdn_metadata(torch, layers, trace_tokens)
    key = torch.empty((layers, trace_tokens, heads, 128), device="cuda")
    delta = torch.empty_like(key)
    states = torch.empty((layers, heads, 128, 128), device="cuda")
    ref_states = torch.empty_like(states)
    ref_keys, ref_deltas, ref_decay = torch.empty_like(key), torch.empty_like(delta), torch.empty_like(decay)
    seed_state = torch.randn_like(states).mul_(0.01)
    seed_key, seed_delta = torch.randn_like(key).mul_(0.05), torch.randn_like(delta).mul_(0.1)
    seed_decay = torch.rand_like(decay).mul_(0.2).add_(0.8)
    qkv, z, b, a, a_log, bias, gamma = [
        torch.randn(shape, dtype=torch.bfloat16, device="cuda")
        for shape in ((width, 8192), (width, 4096), (width, 32), (width, 32), (32,), (32,), (128,))
    ]
    out = torch.empty((2, width, heads, 128), device="cuda", dtype=torch.bfloat16)
    ref_out = torch.empty_like(out)
    next_tree = 0x45032100 if path else 0
    expected_meta = torch.tensor(
        (0, 0x54524545 if next_tree else 0, next_tree, 0, 0, 0, path & 0xFFFFFFFF, path >> 32),
        device="cuda", dtype=torch.uint32,
    ).view(torch.int32)

    def prepare():
        states.copy_(seed_state)
        ref_states.copy_(seed_state)
        key.copy_(seed_key)
        delta.copy_(seed_delta)
        decay.copy_(seed_decay)
        ref_keys.copy_(seed_key)
        ref_deltas.copy_(seed_delta)
        ref_decay.copy_(seed_decay)
        markers.zero_()
        markers[:, 0, :].fill_(-keep)
        meta.copy_(expected_meta)

    def run(state, k, d, dr, target, lazy):
        for index, layer in enumerate((first_layer, last_layer)):
            # The non-lazy scan still reads the current tree header in the
            # same aligned trace arena. Both scans write actual layer slices.
            sm120_verify_scan_head[(heads,)](
                qkv, z, b, a, a_log, bias, gamma, state[layer], k[layer], d[layer], dr[layer], target[index],
                width, **GDN, LAZY_GDN=lazy, TREE_METADATA=True, num_warps=8, num_stages=1,
            )

    def lazy():
        run(states, key, delta, decay, out, True)

    def eager():
        for layer in (first_layer, last_layer):
            _eager_scan[(heads,)](ref_states[layer], ref_keys[layer], ref_deltas[layer], ref_decay[layer],
                                 keep, path, trace_tokens, num_warps=8, num_stages=1)
        run(ref_states, ref_keys, ref_deltas, decay, ref_out, False)

    prepare()
    eager()
    ref_decay.copy_(decay)
    decay.copy_(seed_decay)
    lazy()
    label = f"GDN W{width} path={path:#x}"
    passed = _check_exact(torch, f"{label} output", out, ref_out)
    for layer in (first_layer, last_layer):
        passed &= _check_exact(torch, f"{label} state L{layer}", states[layer], ref_states[layer])
        passed &= _check_exact(torch, f"{label} keys L{layer}", key[layer], ref_keys[layer])
        passed &= _check_exact(torch, f"{label} delta L{layer}", delta[layer], ref_deltas[layer])
        passed &= _check_exact(torch, f"{label} decay L{layer}", decay[layer], ref_decay[layer])
        passed &= (markers[layer, 0] == 0).all().item()
    passed &= torch.equal(meta, expected_meta)
    if passed:
        _time_pair(torch, f"{label} two layers, pending replay through output", lazy, eager, count=10, prepare=prepare)
    return passed


def _moe_case(torch, width):
    routes, n, k, inter = 8, 2048, 2048, 512
    count = width * routes
    slot_bytes = triton.cdiv(DOWN["DOWN_OFF"] + n * (inter // 2 + inter // 16) + 4, 256) * 256
    bank = torch.randint(0, 256, (count, slot_bytes), device="cuda", dtype=torch.uint8)
    for offset, output, inner in ((GATE["GATE_OFF"], inter, k), (GATE["UP_OFF"], inter, k),
                                  (DOWN["DOWN_OFF"], n, inter)):
        weight_bytes = output * (inner // 2)
        scale_end = offset + weight_bytes + output * (inner // 16)
        bank[:, offset + weight_bytes:scale_end].fill_(0x38)
        bank[:, scale_end:scale_end + 4].view(torch.float32).fill_(0.0625)
    index = torch.arange(count, device="cuda", dtype=torch.int32)
    offsets = torch.empty(385, device="cuda", dtype=torch.int32)
    offsets[:count] = index
    offsets[count] = count
    offsets[129:129 + count] = index
    offsets[257:257 + count] = index
    unique = torch.tensor((count, 0), device="cuda", dtype=torch.int32)
    tokens, routes_index = index // routes, index % routes
    bases = index.to(torch.int64) * slot_bytes + bank.data_ptr()
    a = torch.randint(0, 256, (width, k // 2), device="cuda", dtype=torch.uint8)
    a_scales = torch.full((width, k // 16), 0x38, device="cuda", dtype=torch.uint8)
    a_global = torch.full((width,), 0.0625, device="cuda")
    act_codes = torch.empty((count, inter // 2), dtype=torch.uint8, device="cuda")
    act_scales = torch.empty((count, inter // 16), dtype=torch.uint8, device="cuda")
    parts = torch.empty((count, n), dtype=torch.bfloat16, device="cuda")
    sm = torch.cuda.get_device_properties(0).multi_processor_count

    def gate(bn, stages, *, tier=0, quantized=True):
        output = act_codes if quantized else bf16_gates
        compact_gate_up_swiglu_fp4[(4 * sm,)](
            offsets, tokens, bases, unique, a, a_scales, a_global, output,
            **dict(GATE, ACT_PRE_SCALE=16.0 if quantized else 0.0),
            BN=bn, STAGES=stages, TIER=tier, PDL=False,
            ActScales=act_scales if quantized else None, tokens=width,
            num_warps=4, num_stages=stages, maxnreg=128,
        )

    def down(bn, stages, ctas, tier=0):
        compact_down_fp4[(ctas * sm,)](
            offsets, tokens, routes_index, bases, unique, act_codes, act_scales, None, parts, **DOWN,
            BN=bn, STAGES=stages, TIER=tier, PDL=False, tokens=width, num_warps=4, num_stages=stages, maxnreg=128,
        )

    gate_new = partial(gate, *GATE_SCHEDULE)
    gate_old = partial(gate, 32, 2)
    down_new = partial(down, *DOWN_SCHEDULE)
    down_old = partial(down, 128, 2, 4)
    gate_old()
    expected_codes, expected_scales = act_codes.clone(), act_scales.clone()
    gate_new()
    passed = torch.equal(act_codes, expected_codes) and torch.equal(act_scales, expected_scales)
    bf16_gates = torch.empty((count, inter), dtype=torch.bfloat16, device="cuda")
    gate_old(quantized=False)
    expected_gate = bf16_gates.clone()
    gate_new(quantized=False)
    passed &= _check_exact(torch, f"gate_up W{width} BF16 SwiGLU", bf16_gates, expected_gate)
    down_old()
    expected_parts = parts.clone()
    down_new()
    passed &= _check_exact(torch, f"down W{width} BF16", parts, expected_parts)
    gate_new(tier=1)
    down_new(tier=1)
    passed &= torch.equal(act_codes, expected_codes) and torch.equal(act_scales, expected_scales)
    passed &= torch.equal(parts, expected_parts)
    if passed:
        passed &= _time_pair(torch, f"gate_up W{width} resident", gate_new, gate_old)
        passed &= _time_pair(torch, f"down W{width} resident", down_new, down_old,
                             limit=(1.30 if width == 4 else 2.00) / 40)
    return passed


def _gpu():
    import torch

    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        raise SystemExit("GPU checks require a visible SM120 device.")
    print(json.dumps(dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__, triton=triton.__version__,
                          triton_revision=getattr(triton, "__git_revision__", None),
                          revision=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                          seed=8, boundary="synthetic kernel inputs, single GPU, CUDA event time")), flush=True)
    torch.manual_seed(8)
    checks = [_check_tree_attention(torch, warps) for warps in (4, 8)]
    checks.append(_check_sparse(torch))
    checks.extend(_gdn_case(torch, width, path, keep) for width in (4, 8)
                  for path, keep in ((0, 3), (0x410, 3), (0x650, 3), (0x7610, 4), (0x876543210, 9)))
    checks.extend(_moe_case(torch, width) for width in (4, 8))
    if not all(checks):
        raise SystemExit("Wave 8B GPU verification failed.")


def _prepare_packed_checkpoint(source, destination):
    """Opt a trusted fuse-regions checkpoint into the packed sparse schedule."""
    from flagmega import ir
    from flagmega.compiler.ops.attention.codegen.triton.workspaces import (
        reserve_fp8_union_workspaces,
        uses_fp8_union_schedule,
    )
    from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe
    from flagmega.ir.types.dim_expr import ceil_div

    def verify(path):
        subprocess.run([sys.executable, "-m", "flagmega", "verify", str(path),
                        "--expect-stage", "fuse-regions", "--expect-dialect", "high_level", "--json"], check=True)

    verify(source)
    module = ir.load_module(source)
    seen = 0
    points = []
    for point in module.selection_points:
        candidates = []
        for candidate in point.candidates:
            params = candidate.parameters
            if (params.get("variant") == "sm120_gqa_decode_fp8_sparse"
                    and params.get("sparse_decode_top_pages") == 32):
                seen += 1
                if not uses_fp8_union_schedule(params):
                    workspaces = list(params["workspaces"])
                    selected = next(item["type"] for item in workspaces if item["name"] == "gqa_selected_pages")
                    capacity, heads, _ = (dim.fixed_value for dim in selected.shape)
                    old = {name: recipe for name, recipe, _ in params["native_phase_launch_recipes"]}
                    groups = ceil_div(TaskLaunchRecipe.from_data(old["select_pages"]).work_size, heads * 8)
                    dense = TaskLaunchRecipe(groups * heads * (params["num_splits"] + 1), 1, "ordinary")
                    sparse = TaskLaunchRecipe(groups * heads * params["sparse_num_splits"], 1, "ordinary")

                    def reserve(name, dtype, shape, alignment, workspaces=workspaces):
                        workspaces.append(dict(name=name, type=ir.tensor_type(dtype, shape), alignment=alignment,
                                               memory_space="workspace", lifetime="invocation"))

                    reserve_fp8_union_workspaces(reserve, capacity, heads)
                    recipes = (("select_pages", old["select_pages"], 4), ("split_k", dense.to_data(), 8),
                               ("sparse_split_k", sparse.to_data(), 8), ("reduce", old["reduce"], 4))
                    candidate = replace(candidate, parameters=dict(
                        params, workspaces=tuple(workspaces), native_phase_launch_recipes=recipes,
                    ))
            candidates.append(candidate)
        points.append(replace(point, candidates=tuple(candidates)))
    if seen == 0:
        raise SystemExit("The checkpoint has no FP8 sparse candidate with top-32 page selection.")
    ir.emit_module(replace(module, selection_points=tuple(points)), destination)
    verify(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--offline", action="store_true", help="Run the CPU-only SM120 resource audit")
    mode.add_argument("--pack-sparse-ir", nargs=2, type=Path, metavar=("FUSE_REGIONS_IR", "PACKED_IR"),
                      help="Enable the packed schedule in a trusted fuse-regions checkpoint before FlagMega resume")
    args = parser.parse_args()
    if args.offline:
        if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
            parser.error("--offline requires CUDA_VISIBLE_DEVICES=''")
        with tempfile.TemporaryDirectory(prefix="g008-wave8b-") as directory:
            _offline(Path(directory))
    elif args.pack_sparse_ir:
        _prepare_packed_checkpoint(*args.pack_sparse_ir)
    else:
        _gpu()


if __name__ == "__main__":
    main()
