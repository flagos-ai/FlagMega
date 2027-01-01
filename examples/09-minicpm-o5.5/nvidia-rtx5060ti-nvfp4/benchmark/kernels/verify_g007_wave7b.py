#!/usr/bin/env python3
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Wave 7B SM120 verification. Run --offline with CUDA_VISIBLE_DEVICES=''."""

import argparse
import json
import linecache
import os
import re
import subprocess
import tempfile
from functools import partial
from pathlib import Path

import triton
import triton.language as tl
from jinja2 import Environment, StrictUndefined
from triton.backends.compiler import GPUTarget
from triton.backends.nvidia.compiler import get_ptxas
from triton.compiler import ASTSource

from flagmega.compiler.ops.attention.codegen.triton.kernels.platforms.nvidia.sm120.flash_paged_fp8 import (
    flash_paged_fp8_sm120,
)
from flagmega.compiler.ops.attention.codegen.triton.kernels.platforms.nvidia.sm120.flash_sdpa_prefix_split import (
    flash_sdpa_prefix_reduce_sm120,
    flash_sdpa_prefix_split_k_sm120,
)
from flagmega.compiler.ops.attention.codegen.triton.kernels.platforms.nvidia.sm120.gqa_decode_fp8 import (
    gqa_decode_fp8_reduce,
    gqa_decode_fp8_select_pages,
    gqa_decode_fp8_sparse_split_k,
    gqa_decode_fp8_split_k,
)
from flagmega.compiler.ops.attention.codegen.triton.kernels.portable.sdpa import sdpa_portable_kernel
from flagmega.compiler.ops.matmul.codegen.triton.kernels.platforms.nvidia.sm120.nvfp4 import nvfp4_dot_scaled_matmul
from flagmega.compiler.ops.moe.codegen.triton.kernels.platforms.nvidia.sm120.nvfp4_moe_prefill import grouped_down_fp4

PROJECTIONS = (
    ("qkvg", 9216, 2048, (4096, 4608, 5120, 9216), True),
    ("linear_out", 2048, 4096, (), False),
    ("qkvzba_packaged", 12352, 2048, (8192, 12288, 12320, 12352), False),
    ("qkvzba_six", 12352, 2048, (4096, 6144, 8192, 12288, 12320, 12352), False),
    ("residual_4096", 4096, 2048, (), False),
)
TREE_MAGIC = 0x54524545
WARP_LAYOUT = {4: (2, 2), 8: (2, 4)}


@triton.jit(do_not_specialize=["tokens"])
def packaged_projection(
    workspace_pool, rdata_pool, offsets, tokens,
    N: tl.constexpr, K: tl.constexpr, WM: tl.constexpr, WN: tl.constexpr,
    ENDS: tl.constexpr, STRIDES: tl.constexpr, COLUMN_SCALE: tl.constexpr,
):
    ws = workspace_pool + tl.load(offsets)
    weight = rdata_pool + tl.load(offsets + 1)
    scales = rdata_pool + tl.load(offsets + 2)
    codes = ws + tokens.to(tl.int64) * (2 * K)
    activation_scales = codes + tokens.to(tl.int64) * (K // 2)
    result = (workspace_pool + tl.load(offsets + 3)).to(tl.pointer_type(tl.bfloat16))
    residual = (workspace_pool + tl.load(offsets + 4)).to(tl.pointer_type(tl.bfloat16))
    scale = tl.load((rdata_pool + tl.load(offsets + 5)).to(tl.pointer_type(tl.float32)))
    column_scale = None
    if COLUMN_SCALE:
        column_scale = (rdata_pool + tl.load(offsets + 6)).to(tl.pointer_type(tl.float32))
    if len(ENDS):
        outputs = ()
        for part in tl.static_range(len(ENDS)):
            begin = 0 if part == 0 else ENDS[part - 1]
            outputs += (result + tokens.to(tl.int64) * begin,)
        split_ends: tl.constexpr = ENDS
        split_strides: tl.constexpr = STRIDES
    else:
        outputs = None
        split_ends: tl.constexpr = None
        split_strides: tl.constexpr = None
    nvfp4_dot_scaled_matmul(
        codes, activation_scales, weight, scales, result, tokens, scale,
        N, K, 128, 128, 128, WM, WN, 3, 8, True, False, N % 128 == 0,
        N, tl.bfloat16, Residual=residual, residual_stride=N, HAS_RESIDUAL=len(ENDS) == 0,
        ColumnScale=column_scale, SplitOutputs=outputs, SPLIT_STRIDES=split_strides, SPLIT_ENDS=split_ends,
    )


def _projection_params(n, k, ends, column_scale, warps):
    wm, wn = WARP_LAYOUT[warps]
    return dict(N=n, K=k, WM=wm, WN=wn, ENDS=ends,
                STRIDES=tuple(hi - lo for lo, hi in zip((0, *ends), ends, strict=False)),
                COLUMN_SCALE=column_scale)


def _compile(kernel, types, constants, warps, stages, directory, name):
    missing = set(kernel.arg_names) - set(types) - set(constants)
    constants = {**constants, **{param.name: param.default for param in kernel.params
                                 if param.name in missing and param.has_default}}
    signature = {key: types[key] if key in types else "constexpr" for key in kernel.arg_names}
    attrs = {(kernel.arg_names.index(key),): [["tt.divisibility", 16]]
             for key, dtype in types.items() if dtype.startswith("*")}
    compiled = triton.compile(ASTSource(kernel, signature, constants, attrs),
                              target=GPUTarget("cuda", 120, 32),
                              options={"num_warps": warps, "num_stages": stages})
    ptx, cubin = directory / f"{name}.ptx", directory / f"{name}.cubin"
    ptx.write_text(compiled.asm["ptx"])
    arch = re.search(r"^\.target (sm_120[a-z]?)", compiled.asm["ptx"], re.MULTILINE)[1]
    ptxas = subprocess.run([get_ptxas(120).path, "-v", f"-arch={arch}", str(ptx), "-o", str(cubin)],
                           check=False, text=True, capture_output=True)
    if ptxas.returncode:
        raise RuntimeError(ptxas.stderr)
    dump = subprocess.check_output(["cuobjdump", "-res-usage", str(cubin)], text=True)
    usage = {key: int(re.search(rf"\b{key}:(\d+)", dump)[1]) for key in ("REG", "SHARED", "STACK", "LOCAL")}
    usage["SMEM"] = int(compiled.metadata.shared)
    usage["ld.global.b8"] = len(re.findall(r"\bld\.global(?:\.[\w:]+)*\.b8\b", compiled.asm["ptx"]))
    usage["spill_bytes"] = sum(map(int, re.findall(r"(\d+) bytes spill (?:stores|loads)", ptxas.stderr)))
    print(json.dumps({"kernel": name, **usage, "ptxas": ptxas.stderr.strip(), "cuobjdump": dump.strip()}), flush=True)
    return usage


def _types(names, kind):
    return dict.fromkeys(names.split(), kind)


def _down_params(bf16_atomic=False):
    return dict(DOWN_OFF=1179904, EXPERTS=256, TOP_K=8, N=2048, K=512, BM=64, BN=128, BK=128,
                STAGES=2, STAGE_MODE=1, DIRECT_RESIDENT_GRID=True, ACT_PRE_SCALE=16.0, BF16_ATOMIC=bf16_atomic)


def _decode_params(storage_rows=258):
    return dict(Q_STRIDE_T=4096, Q_STRIDE_H=256, Q_STRIDE_D=1, KV_HEADS=2, G=8,
                PAGE_SIZE=256, STORAGE_ROWS=storage_rows, LAYERS=10, SCALE_LOG2=0.0625 * 1.4426950408889634,
                IS_RAGGED=False)


def _offline(directory):
    failed = []

    def audit(kernel, types, params, warps, stages, name, *, smem=None, smem_limit=None, regs=255, no_bytes=False):
        usage = _compile(kernel, types, params, warps, stages, directory, name)
        passed = (
            usage["STACK"] == usage["LOCAL"] == usage["spill_bytes"] == 0
            and usage["REG"] <= regs and (smem is None or usage["SMEM"] == smem)
            and (smem_limit is None or usage["SMEM"] <= smem_limit)
            and (not no_bytes or usage["ld.global.b8"] == 0)
        )
        return passed

    for name, n, k, ends, scale in PROJECTIONS:
        for warps in (4, 8):
            if audit(packaged_projection,
                     dict(workspace_pool="*u8", rdata_pool="*u8", offsets="*i64", tokens="i32"),
                     _projection_params(n, k, ends, scale, warps), warps, 3, f"{name}_w{warps}",
                     smem=36864, regs=240, no_bytes=True):
                break
        else:
            failed.append(name)

    down = {
        **_types("Resident Cold ActCodes ActScales", "*u8"), **_types("ExpertSlots", "*i64"),
        **_types("Offsets SortedTokens SortedRoutes TaskOffsets", "*i32"), **_types("Scores", "*fp32"),
    }
    for atomic in (False, True):
        dtype = "*bf16" if atomic else "*i32"
        name = "grouped_down_bf16x2" if atomic else "grouped_down_s32"
        if not audit(grouped_down_fp4, {**down, "AccumOut": dtype}, _down_params(atomic), 4, 2,
                     name, smem=27648, regs=180):
            failed.append(name)

    prefix = {**_types("Q K V PrefixK PrefixV", "*bf16"), "Bounds": "*i32",
              **_types("PartialM PartialL PartialAcc", "*fp32")}
    tests = [
        (flash_sdpa_prefix_split_k_sm120, prefix,
         dict(Q_TOKENS=15, KV_TOKENS=15, Q_HEADS=8, KV_HEADS=2, PREFIX_CAP=4096, SPLITS=16, SCALE=0.0625),
         "prefix_split", 40960, 230),
        (flash_sdpa_prefix_reduce_sm120,
         {key: dtype for key, dtype in prefix.items() if key in ("Bounds", "PartialM", "PartialL", "PartialAcc")}
         | {"Out": "*bf16"}, dict(ROWS=120, SPLITS=16), "prefix_reduce", 40960, 230),
    ]

    common = _decode_params()
    geometry = dict(BN=64, STAGES=1)
    params = {**common, **geometry}
    inputs = dict(q_ptr="*bf16", cache="*u8", pages="*i32", slots="*i64", offsets="*i32",
                  lengths="*i32", tokens="i32", layer="i32")
    partials = _types("partial_m partial_l partial_acc", "*fp32")
    for tree in (False, True):
        suffix = "_tree" if tree else ""
        for top in (0, 32):
            tests.append((
                gqa_decode_fp8_split_k, inputs | partials,
                dict(params, BM=64, SPLITS=36, SPARSE_DECODE_TOP_PAGES=top, TREE_VERIFY_ENABLED=tree),
                f"dense{suffix}_top{top}", None, 255,
            ))
        tests.append((
            gqa_decode_fp8_sparse_split_k, inputs | partials | {"selected_pages": "*i32"},
            dict(params, BM=16, SPLITS=12, SPARSE_DECODE_TOP_PAGES=32, TREE_VERIFY_ENABLED=tree),
            f"sparse{suffix}", 38912, 255,
        ))
        tests.append((
            gqa_decode_fp8_select_pages, inputs | {"selected_pages": "*i32"},
            dict({k: v for k, v in common.items() if k != "SCALE_LOG2"}, SPARSE_DECODE_TOP_PAGES=32,
                 MAX_PAGES=1024, TREE_VERIFY_ENABLED=tree),
            f"select_pages{suffix}", None, 255,
        ))
        for sparse_splits in (0, 12):
            reduce_types = {key: inputs[key] for key in ("slots", "offsets", "lengths", "tokens")}
            tests.append((
                gqa_decode_fp8_reduce, partials | reduce_types | {"out": "*bf16", "gate_ptr": "*bf16"},
                dict(O_STRIDE_T=4096, O_STRIDE_H=256, O_STRIDE_D=1, Q_HEADS=16, SPLITS=36,
                     GATE_STRIDE_T=4096, GATE_STRIDE_H=256, SPARSE_SPLITS=sparse_splits, TREE_VERIFY_ENABLED=tree),
                f"decode_reduce{suffix}_sparse{sparse_splits}", None, 255,
            ))
    flash_types = inputs | {"out": "*bf16"}
    flash_params = dict(common, **geometry, O_STRIDE_T=4096, O_STRIDE_H=256, O_STRIDE_D=1, BM=64)
    for top in (0, 32):
        tests.append((flash_paged_fp8_sm120, flash_types, dict(flash_params, SPARSE_TOP_PAGES=top),
                      f"paged_prefill_top{top}", None, 255))
    for kernel, types, constants, name, limit, regs in tests:
        if not audit(kernel, types, constants, 4, 1, name, smem_limit=limit, regs=regs):
            failed.append(name)
    rope = _rotary_kernel()
    for tree in (False, True):
        tests_pass = audit(
            rope, dict(sequence_lengths="*i32", cosine="*bf16", sine="*bf16"),
            dict(sequence_size=16, head_dim=128, theta=10000.0, attention_scaling=1.0,
                 elements_per_program=128, TREE_VERIFY_ENABLED=tree),
            4, 1, f"rope_tree_{tree}",
        )
        if not tests_pass:
            failed.append(f"rope_tree_{tree}")
    if failed:
        raise SystemExit(f"Resource gates failed for {', '.join(failed)}")


def _rotary_kernel():
    from triton.language.extra.cuda import libdevice

    root = Path(__file__).resolve().parents[5]
    template = root / "src/flagmega/compiler/ops/attention/codegen/triton/templates/rotary_embedding/decode.py.jinja"
    code = Environment(undefined=StrictUndefined).from_string(template.read_text()).render()
    filename = f"{template}:standalone"
    linecache.cache[filename] = (len(code), None, code.splitlines(keepends=True), filename)
    namespace = {"triton": triton, "tl": tl, "libdevice": libdevice, "__name__": __name__}
    exec(compile(code, filename, "exec"), namespace)
    return namespace["_flagmega_rotary_embedding"]


def _timings(name, launch, *, baseline=None, count=1, limit=None):
    from triton.testing import do_bench_cudagraph

    def measure(fn):
        def repeat():
            for _ in range(count):
                fn()

        return [do_bench_cudagraph(repeat) for _ in range(2)]

    timings = measure(launch)
    result = {"check": name, "repetitions_per_graph": count, "candidate_ms": timings}
    if baseline is not None:
        result["baseline_ms"] = measure(baseline)
    print(json.dumps(result), flush=True)
    if limit is not None:
        return max(timings) <= limit
    return True


def _check_projections(torch):
    passed = True
    warps_by_case = {"qkvg": 8, "linear_out": 4, "qkvzba_packaged": 8,
                     "qkvzba_six": 8, "residual_4096": 4}
    for name, n, k, ends, column_scale in PROJECTIONS:
        warps = warps_by_case[name]
        for tokens in (129, 8192):
            # Each FP4 lane decodes to 1 and each e4m3 scale is 1.
            weight_bytes = n * (k // 2)
            scale_bytes = triton.cdiv(n, 128) * triton.cdiv(k // 16, 4) * 512
            rdata = torch.empty(weight_bytes + scale_bytes + 4 * (n + 1), dtype=torch.uint8, device="cuda")
            rdata[:weight_bytes].fill_(0x22)
            rdata[weight_bytes:weight_bytes + scale_bytes].fill_(0x38)
            weight_scaling = rdata[weight_bytes + scale_bytes:].view(torch.float32)
            weight_scaling[0] = 1 / k
            weight_scaling[1:] = 1 + (torch.arange(n, device="cuda") % 4) / 8
            a_start = 256 + 2 * k * tokens
            as_start = a_start + tokens * (k // 2)
            out_start = triton.cdiv(as_start + tokens * (k // 16), 256) * 256
            residual_start = out_start + tokens * n * 2
            ws = torch.empty(residual_start + (0 if ends else tokens * n * 2),
                             dtype=torch.uint8, device="cuda")
            ws[a_start:as_start].fill_(0x22)
            ws[as_start:out_start].fill_(0x38)
            if not ends:
                ws[residual_start:].view(torch.bfloat16).fill_(-0.25)
            offsets = torch.tensor((256, 0, weight_bytes, out_start, residual_start,
                                    weight_bytes + scale_bytes, weight_bytes + scale_bytes + 4),
                                   dtype=torch.int64, device="cuda")
            params = _projection_params(n, k, ends, column_scale, warps)
            grid = (triton.cdiv(tokens, 128) * triton.cdiv(n, 128),)

            launch = partial(packaged_projection[grid], ws, rdata, offsets, tokens,
                             **params, num_warps=warps, num_stages=3)

            launch()
            out = ws[out_start:residual_start].view(torch.bfloat16)
            if ends:
                chunks = out.split([tokens * stride for stride in params["STRIDES"]])
                out = torch.cat([chunk.view(tokens, size) for chunk, size in
                                 zip(chunks, params["STRIDES"], strict=True)], dim=1)
            else:
                out = out.view(tokens, n)
            exact = weight_scaling[1:].to(torch.bfloat16) if column_scale else torch.full_like(out[0], 1)
            if not ends:
                exact -= 0.25
            torch.testing.assert_close(out, exact.expand_as(out), rtol=0, atol=0)
            if tokens == 8192:
                limit = {"qkvg": 1.50, "qkvzba_packaged": 1.50, "linear_out": 0.62}.get(name)
                passed &= _timings(f"{name} p{tokens}", launch, limit=limit)
    return passed


def _check_grouped_down(torch):
    tokens, experts, routes, n, k = 8192, 256, 8, 2048, 512
    token = torch.arange(tokens, device="cuda").repeat_interleave(routes)
    route = torch.arange(routes, device="cuda").repeat(tokens)
    expert = (token + route) % experts
    order = torch.argsort(expert, stable=True)
    sorted_tokens = token[order].to(torch.int32)
    sorted_routes = route[order].to(torch.int32)
    rows = tokens * routes
    per_expert = rows // experts
    offsets = torch.arange(experts + 1, device="cuda", dtype=torch.int32) * per_expert
    tasks = offsets // 64
    # The resident expert lookup reads a task-to-expert table after the offsets.
    task_experts = torch.arange(experts, device="cuda", dtype=torch.int32).repeat_interleave(per_expert // 64)
    tasks_and_ids = torch.cat((tasks, task_experts))
    down_offset, payload = 1179904, n * (k // 2 + k // 16)
    slot_bytes = triton.cdiv(down_offset + payload + 4, 256) * 256
    bank = torch.empty((experts, slot_bytes), device="cuda", dtype=torch.uint8)
    bank[:, down_offset:down_offset + n * k // 2].fill_(0x22)
    bank[:, down_offset + n * k // 2:down_offset + payload].fill_(0x38)
    bank[:, down_offset + payload:down_offset + payload + 4].view(torch.float32).fill_(1)
    slots = torch.arange(experts, device="cuda", dtype=torch.int64) * slot_bytes
    scores = torch.full((tokens, routes), 1 / routes, device="cuda", dtype=torch.float32)
    activations = torch.full((rows, k // 2), 0x22, device="cuda", dtype=torch.uint8)
    scales = torch.full((rows, k // 16), 0x38, device="cuda", dtype=torch.uint8)
    grid = (rows // 64 * (n // 128),)
    passed = True
    for atomic in (False, True):
        accum = torch.zeros((tokens, n), device="cuda", dtype=torch.bfloat16 if atomic else torch.int32)

        launch = partial(
            grouped_down_fp4[grid], bank, bank, slots, offsets, sorted_tokens, sorted_routes, scores,
            activations, scales, None, accum, TaskOffsets=tasks_and_ids, **_down_params(atomic),
            num_warps=4, num_stages=2,
        )

        for _ in range(2):
            accum.zero_()
            launch()
            expected = k / 16 * (1 if atomic else 65536)
            assert (accum == expected).all().item()
        # Reset outside the measured boundary, as in the resident down stage.
        passed &= _timings(f"grouped_down_{'bf16x2' if atomic else 's32'} p8192 x40", launch,
                           count=40, limit=None if atomic else 75)
    return passed


def _check_prefix(torch):
    query = torch.randn((15, 8, 256), device="cuda", dtype=torch.bfloat16)
    key, value = [torch.randn((15, 2, 256), device="cuda", dtype=torch.bfloat16) for _ in range(2)]
    prefix_k, prefix_v = [torch.randn((4096, 2, 256), device="cuda", dtype=torch.bfloat16) for _ in range(2)]
    bounds = torch.tensor((4091, 4091), device="cuda", dtype=torch.int32)
    stats = [torch.empty((16, 120), device="cuda", dtype=torch.float32) for _ in range(2)]
    accum = torch.empty((16, 120, 256), device="cuda", dtype=torch.float32)
    candidate, reference = torch.empty_like(query), torch.empty_like(query)

    def launch():
        flash_sdpa_prefix_split_k_sm120[(32,)](
            query, key, value, prefix_k, prefix_v, bounds, *stats, accum, 15, 15, 8, 2, 4096, 16, 0.0625,
            num_warps=4, num_stages=1,
        )
        flash_sdpa_prefix_reduce_sm120[(120,)](bounds, *stats, accum, candidate, 120, 16, num_warps=4)

    def portable():
        sdpa_portable_kernel[(120,)](
            query, key, value, reference, 15, 15, 4096, prefix_k, prefix_v, bounds,
            8, 2, 256, 256, 32, 0.0625, False, True, True, 4096, tl.bfloat16, num_warps=4,
        )

    for length in (0, 1, 66, 512, 1024, 4096):
        bounds[1] = 4091 + length
        launch()
        portable()
        diff = candidate.float() - reference.float()
        abs_max = diff.abs().max().item()
        rel_l2 = (diff.norm() / reference.float().norm()).item()
        print(json.dumps(dict(check="prefix numerics", length=length, max_abs=abs_max, rel_l2=rel_l2)))
        assert abs_max < 2e-2 and rel_l2 < 5e-3
    return _timings("prefix p4096 x5", launch, baseline=portable, count=5, limit=0.18)


def _signed_word(value):
    return (value + (1 << 31)) % (1 << 32) - (1 << 31)


def _pack_nibbles(values):
    return sum(value << (4 * index) for index, value in enumerate(values))


def _metadata(torch, base, parents):
    depths = [0]
    for parent in parents[1:]:
        depths.append(depths[parent] + 1)
    packed_parents, packed_depths = _pack_nibbles(parents), _pack_nibbles(depths)
    words = (base, TREE_MAGIC, _signed_word(packed_parents), _signed_word(packed_parents >> 32),
             _signed_word(packed_depths), _signed_word(packed_depths >> 32), 0, 0)
    return torch.tensor(words, device="cuda", dtype=torch.int32), depths, packed_parents


def _check_decode(torch):
    passed = True
    for base in (65, 32768, 65535):
        page_count = triton.cdiv(base + 16, 256)
        planes = torch.zeros((page_count, 2, 258 * 2 * 256), device="cuda", dtype=torch.uint8)
        live = planes[..., :256 * 2 * 256]
        live.copy_(torch.randn(live.shape, device="cuda").to(torch.float8_e4m3fn).view(torch.uint8))
        planes[..., 256 * 2 * 256:].view(torch.float16).fill_(0.125)
        pages = torch.arange(page_count, device="cuda", dtype=torch.int32)
        offsets = torch.zeros(2, device="cuda", dtype=torch.int32)
        slots = torch.tensor([base], device="cuda", dtype=torch.int64)
        sparse = base >= 32768
        top, sparse_splits = (32, 12) if sparse else (0, 0)
        common = dict(_decode_params(), LAYERS=1)
        parents = (0, 0, 0, 1, 2, 3, 3, 4, 5, 5, 7, 8, 8, 9, 10, 12)
        widths = (4, 8, 16)
        for width in widths:
            lengths, depths, packed = _metadata(torch, base, parents[:width])
            query = torch.randn((width, 16, 256), device="cuda", dtype=torch.bfloat16)
            out = torch.empty_like(query)
            stats = [torch.empty((36, width, 16), device="cuda", dtype=torch.float32) for _ in range(2)]
            acc = torch.empty((36, width, 16, 256), device="cuda", dtype=torch.float32)
            selected = torch.empty((width, 2, 32), device="cuda", dtype=torch.int32)

            def launch(
                q, output, cache, row_slots, row_lengths, *, tree=False, explicit=0, bounded=True,
                sparse=sparse, top=top, sparse_splits=sparse_splits, common=common, pages=pages, offsets=offsets,
                stats=stats, acc=acc, selected=selected,
            ):
                size = q.shape[0]
                kv = (q, cache, pages, row_slots, offsets, row_lengths)
                scratch = (*stats, acc)
                if sparse:
                    select_params = {key: value for key, value in common.items() if key != "SCALE_LOG2"}
                    gqa_decode_fp8_select_pages[(size * 2,)](
                        *kv, selected, size, 0, **select_params, SPARSE_DECODE_TOP_PAGES=top, MAX_PAGES=1024,
                        TREE_VERIFY_ENABLED=tree, num_warps=4,
                    )
                    gqa_decode_fp8_sparse_split_k[(size * 2 * sparse_splits,)](
                        *kv, selected, *scratch, size, 0, **common, BM=16, BN=64, STAGES=1, SPLITS=sparse_splits,
                        SPARSE_DECODE_TOP_PAGES=top, TREE_VERIFY_ENABLED=tree, tree_parents_packed=explicit,
                        num_warps=4,
                    )
                gqa_decode_fp8_split_k[(triton.cdiv(size, 8) * 2 * 36,)](
                    *kv, *scratch, size, 0, **common, BM=64, BN=64, STAGES=1, SPLITS=36,
                    SPARSE_DECODE_TOP_PAGES=top, TREE_VERIFY_ENABLED=tree, tree_parents_packed=explicit, num_warps=4,
                )
                reduce_metadata = dict(slots=row_slots, offsets=offsets, lengths=row_lengths,
                                       SPARSE_SPLITS=sparse_splits, TREE_VERIFY_ENABLED=tree) if bounded else {}
                gqa_decode_fp8_reduce[(size * 16 * 8,)](
                    *scratch, output, size, 4096, 256, 1, 16, 36, **reduce_metadata, num_warps=4,
                )

            launch(query, out, planes, slots, lengths, tree=True)
            result = out.clone()
            cleared = lengths.clone()
            cleared[1] = 0
            if packed:
                launch(query, out, planes, slots, cleared, explicit=packed)
                torch.testing.assert_close(out, result, rtol=0, atol=0)

            cache_rows = live.view(page_count, 2, 256, 512).transpose(1, 2).reshape(-1, 2, 512)
            compact = planes.clone()
            for token in range(width):
                path = [token]
                while path[-1]:
                    path.append(parents[path[-1]])
                path.reverse()
                for i, node in enumerate(path):
                    page, offset = divmod(base + i, 256)
                    compact[page, :, offset * 512:(offset + 1) * 512] = cache_rows[base + node]
                branch_slots = torch.tensor([base + depths[token]], device="cuda", dtype=torch.int64)
                launch(query[token:token + 1], out[token:token + 1], compact, branch_slots, cleared)
            mismatches = (out != result).sum().item()
            print(json.dumps(dict(check="tree vs serial", base=base, width=width, mismatches=mismatches)))
            passed &= mismatches == 0

            rope = _rotary_kernel()
            cosine = torch.empty((width, 128), device="cuda", dtype=torch.bfloat16)
            sine = torch.empty_like(cosine)
            rope[(width,)](lengths, cosine, sine, width, 128, 10000.0, 1.0, 128, TREE_VERIFY_ENABLED=True)
            for token, depth in enumerate(depths):
                scalar = torch.tensor([base + depth], device="cuda", dtype=torch.int32)
                cos_ref, sin_ref = torch.empty_like(cosine[token]), torch.empty_like(sine[token])
                rope[(1,)](scalar, cos_ref, sin_ref, 1, 128, 10000.0, 1.0, 128)
                torch.testing.assert_close(cosine[token], cos_ref, rtol=0, atol=0)
                torch.testing.assert_close(sine[token], sin_ref, rtol=0, atol=0)

            if not sparse:
                launch(query, out, planes, slots, cleared)
                result = out.clone()
                launch(query, out, planes, slots, cleared, bounded=False)
                torch.testing.assert_close(out, result, rtol=0, atol=0)
                _timings(f"dense decode P{base} T{width}",
                         partial(launch, query, out, planes, slots, cleared),
                         baseline=partial(launch, query, out, planes, slots, cleared, bounded=False))
            else:
                _timings(f"sparse tree decode P{base} T{width}",
                         partial(launch, query, out, planes, slots, lengths, tree=True))
    return passed


def _gpu():
    import torch

    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        raise SystemExit("GPU verification requires a visible NVIDIA SM120 device.")
    print(json.dumps(dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__, triton=triton.__version__,
                          revision=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip())))
    torch.manual_seed(7)
    outcomes = [_check_projections(torch), _check_grouped_down(torch), _check_prefix(torch), _check_decode(torch)]
    if not all(outcomes):
        raise SystemExit("One or more Wave 7B GPU gates failed.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true", help="Run the CPU-only SM120 resource audit")
    args = parser.parse_args()
    if args.offline:
        if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
            parser.error("--offline requires CUDA_VISIBLE_DEVICES=''")
        with tempfile.TemporaryDirectory(prefix="g007-wave7b-") as directory:
            _offline(Path(directory))
    else:
        _gpu()


if __name__ == "__main__":
    main()
