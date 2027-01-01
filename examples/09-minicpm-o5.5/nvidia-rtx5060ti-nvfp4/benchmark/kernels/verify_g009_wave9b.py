#!/usr/bin/env python3
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Wave 9B SM120 validation. Use --offline with CUDA_VISIBLE_DEVICES='' for the CPU audit."""

import argparse
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from functools import partial
from pathlib import Path

import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.backends.nvidia.compiler import get_ptxas
from triton.compiler import ASTSource

from flagmega.compiler.ops.attention.codegen.triton.kernels.platforms.nvidia.sm120.gqa_decode_fp8 import (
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

SPLITS = 36
SPARSE_SPLITS = 12
TOP_PAGES = 32
FANOUT = 8
DECODE = dict(
    Q_STRIDE_T=4096, Q_STRIDE_H=256, Q_STRIDE_D=1, KV_HEADS=2, G=8, PAGE_SIZE=256, STORAGE_ROWS=258,
    LAYERS=10, SCALE_LOG2=0.0625 * 1.4426950408889634, IS_RAGGED=True,
)
REDUCE = dict(O_STRIDE_T=4096, O_STRIDE_H=256, O_STRIDE_D=1, Q_HEADS=16, SPLITS=SPLITS)
GDN = dict(
    HEADS=32, KEY_HEADS=16, QKV_STRIDE=8192, QKV_DTYPE=tl.bfloat16, GATE_DTYPE=tl.bfloat16,
    OUT_DTYPE=tl.bfloat16, TILED=False, ADD_EPSILON=False, ROUND_QK=False, ROUND_BETA=True, ROUND_CORE=False,
    SIGMOID_GATE=False, EPSILON=1e-6, QK_EPSILON=1e-12,
)
GATE = dict(GATE_OFF=0, UP_OFF=589952, N=512, K=2048, BM=16, BK=256, ACT_PRE_SCALE=16.0, FORCE_MMA=True)
DOWN = dict(DOWN_OFF=1179904, TOP_K=8, N=2048, K=512, BM=16, BK=256, ACT_PRE_SCALE=16.0)
UNION_TYPES = dict(selected_pages="*i32", union_pages="*i32", union_tok_mask="*u8", union_ranks="*u8",
                   union_count="*i32")


def record(**data):
    print(json.dumps(data), flush=True)


def command(argv):
    result = subprocess.run(argv, text=True, capture_output=True)
    if result.returncode:
        raise RuntimeError(f"{shlex.join(map(str, argv))}\n{result.stdout}{result.stderr}")
    return result


def types(names, dtype):
    return dict.fromkeys(names.split(), dtype)


def audit_kernel(directory, name, kernel, signature, constants, *, warps=4, stages=1, maxnreg=None,
                 shared_limit=None, ptx_pattern=None, min_instructions=1):
    for param in kernel.params:
        if param.name not in signature and param.name not in constants and param.has_default:
            constants[param.name] = param.default
    attrs = {(index,): [["tt.divisibility", 16]] for index, arg in enumerate(kernel.arg_names)
             if signature.get(arg, "").startswith("*")}
    signature = {arg: signature.get(arg, "constexpr") for arg in kernel.arg_names}
    options = dict(num_warps=warps, num_stages=stages, maxnreg=maxnreg)
    compiled = triton.compile(ASTSource(kernel, signature, constants, attrs),
                              target=GPUTarget("cuda", 120, 32), options=options)
    ptx = compiled.asm["ptx"]
    if not re.search(r"^\.target sm_120a\b", ptx, re.MULTILINE):
        raise RuntimeError(f"{name}: expected SM120a PTX")
    ptx_file = directory / f"{name}.ptx"
    cubin = ptx_file.with_suffix(".cubin")
    ptx_file.write_text(ptx)
    ptxas = get_ptxas(120).path
    cuobjdump = shutil.which("cuobjdump") or "/usr/local/cuda/bin/cuobjdump"
    assemble = [ptxas, "-v", "-arch=sm_120a", "-lineinfo", str(ptx_file), "-o", str(cubin)]
    dump = [cuobjdump, "-res-usage", str(cubin)]
    log = command(assemble).stderr
    resources = command(dump).stdout
    usage = {key: int(re.search(rf"\b{key}:(\d+)", resources)[1]) for key in ("REG", "STACK", "LOCAL", "SHARED")}
    # cuobjdump SHARED includes the device-reserved part of the cubin section.
    usage["SMEM"] = int(compiled.metadata.shared + compiled.metadata.static_shared)
    for kind in ("stores", "loads"):
        usage[f"spill_{kind}"] = int(re.search(rf"(\d+) bytes spill {kind}", log)[1])
    instructions = len(re.findall(ptx_pattern, ptx)) if ptx_pattern else None
    # A Triton launch uses its own cubin, so check that cubin's ptxas metadata too.
    metadata = compiled.metadata
    valid = (
        usage["REG"] <= (maxnreg or 255)
        and usage["STACK"] == usage["LOCAL"] == usage["spill_stores"] == usage["spill_loads"] == 0
        and metadata.ptxas_stack_frame_bytes == metadata.ptxas_spill_store_bytes == metadata.ptxas_spill_load_bytes == 0
        and (shared_limit is None or usage["SMEM"] <= shared_limit)
        and (instructions is None or instructions >= min_instructions)
    )
    record(kernel=name, warps=warps, stages=stages, **usage, ptx_pattern=ptx_pattern, instructions=instructions,
           commands=[assemble, dump], ptxas=log.strip(), cuobjdump=resources.strip(), passed=valid)
    return valid


def offline_audit(directory):
    failures = []

    def audit(name, kernel, signature, constants, **constraints):
        if not audit_kernel(directory, name, kernel, signature, constants, **constraints):
            failures.append(name)

    gate_types = types("Offsets SortedTokens UniqueCount", "*i32") | dict(ExpertBases="*i64", tokens="i32")
    gate_types |= types("ACodes AScales ActOut ActScales", "*u8") | dict(AGlobals="*fp32")
    down_types = types("Offsets SortedTokens SortedRoutes UniqueCount", "*i32") | dict(ExpertBases="*i64")
    down_types |= types("ActCodes ActScales", "*u8") | dict(PartsOut="*bf16", tokens="i32")
    for tier, name in enumerate(("resident", "cold")):
        audit(f"gate_bn64_s2_{name}", compact_gate_up_swiglu_fp4, gate_types,
              dict(GATE, BN=64, STAGES=2, TIER=tier, PDL=False), stages=2, maxnreg=128, shared_limit=24576)
        bf16_gate = {key: value for key, value in gate_types.items() if key != "ActScales"} | dict(ActOut="*bf16")
        audit(f"gate_bf16_bn64_s2_{name}", compact_gate_up_swiglu_fp4, bf16_gate,
              dict(GATE, BN=64, STAGES=2, TIER=tier, PDL=False, ACT_PRE_SCALE=0.0),
              stages=2, maxnreg=128, shared_limit=24576)
        audit(f"down_bn128_s2_{name}", compact_down_fp4, down_types,
              dict(DOWN, BN=128, STAGES=2, TIER=tier, PDL=False), stages=2, maxnreg=128, shared_limit=24576)

    decode_types = (
        dict(q_ptr="*bf16", cache="*u8", pages="*i32", slots="*i64", offsets="*i32", lengths="*i32",
             tokens="i32", layer="i32") | types("partial_m partial_l partial_acc", "*fp32")
    )
    for tree in (False, True):
        for ragged in (False, True):
            params = dict(DECODE, BN=64, STAGES=1, TREE_VERIFY_ENABLED=tree, IS_RAGGED=ragged)
            suffix = f"{'tree' if tree else 'linear'}_{'ragged' if ragged else 'slots'}"
            for union in (False, True):
                audit(f"split_k_{suffix}{'_union' if union else ''}", gqa_decode_fp8_split_k,
                      decode_types | (UNION_TYPES if union else {}),
                      dict(params, BM=64, SPLITS=SPLITS, SPARSE_DECODE_TOP_PAGES=TOP_PAGES if union else 0),
                      shared_limit=37376, ptx_pattern=r"mma\.sync[^;\n]*\.f32\.e4m3\.e4m3\.f32")
            for packed in (False, True):
                audit(f"sparse_split_k_{suffix}_{'union' if packed else 'per_token'}", gqa_decode_fp8_sparse_split_k,
                      decode_types | (UNION_TYPES if packed else dict(selected_pages="*i32")),
                      dict(params, BM=64 if packed else 16, SPLITS=SPARSE_SPLITS, SPARSE_DECODE_TOP_PAGES=TOP_PAGES),
                      warps=8 if packed else 4)
    reduce_types = {name: decode_types[name] for name in
                    ("slots", "offsets", "lengths", "partial_m", "partial_l", "partial_acc", "tokens")}
    audit("reduce_tree_fp32_output", gqa_decode_fp8_reduce, reduce_types | dict(out="*fp32"),
          dict(REDUCE, TREE_VERIFY_ENABLED=True, IS_RAGGED=True))
    audit("reduce_union_bf16_output", gqa_decode_fp8_reduce, reduce_types | dict(out="*bf16"),
          dict(REDUCE, TREE_VERIFY_ENABLED=True, IS_RAGGED=True, SPARSE_SPLITS=SPARSE_SPLITS))

    scan_types = types("qkv_ptr z_ptr b_ptr a_ptr a_log_ptr dt_bias_ptr norm_w_ptr output_ptr", "*bf16")
    scan_types |= types("state_in_ptr trace_k_ptr trace_delta_ptr trace_decay_ptr", "*fp32") | dict(tokens="i32")
    for width in (8, 16):
        for lazy in (False, True):
            audit(f"scan_trace{width}_{'lazy' if lazy else 'eager'}", sm120_verify_scan_head, scan_types,
                  dict(GDN, TRACE_TOKENS=width, LAZY_GDN=lazy, TREE_METADATA=True), warps=8,
                  ptx_pattern=r"ld\.global\.v2\.u32", min_instructions=2)
    audit("scan_fp16_qkv_scalar", sm120_verify_scan_head, scan_types | dict(qkv_ptr="*fp16"),
          dict(GDN, QKV_DTYPE=tl.float16, TREE_METADATA=True, LAZY_GDN=True), warps=8)
    if failures:
        raise RuntimeError(f"SM120a resource gate failed for {', '.join(failures)}")


def verify_union_emission(directory):
    from flagmega import ir
    from flagmega.compiler.ops.attention.codegen.triton.workspaces import uses_fp8_union_schedule
    from flagmega.ir.schemas.states.paged_attention import PagedAttentionStateConfig

    class PagedDecode(ir.Module):
        def forward(self):
            config = PagedAttentionStateConfig(
                10, 2, 256, num_blocks=129, cache_dtype=ir.DType.UINT8, kv_quant="fp8_e4m3",
                max_num_seqs=1, max_batched_tokens=8,
            )
            q = self.input("q", ir.tensor_type(ir.VectorType(ir.DType.BFLOAT16, (8,)), (config.tokens, 16, 32)))
            state = self.input("state", config.ref_type)
            layer = ir.F.builtin.scalar_const(ir.tensor_type("int32", ()), 0)
            out = ir.F.nn.paged_attention(q, state, layer_id=layer, layout=("seq", "head", "dim"),
                                          scale=0.0625, hidden_size=4096)
            self.function("main", (q, state), (out,))

    def flagmega(*args):
        argv = [sys.executable, "-m", "flagmega", *map(str, args), "--json"]
        result = subprocess.run(argv, capture_output=True, text=True,
                                env=dict(os.environ, FLAGMEGA_DECODE_SPARSE_TOP_PAGES=str(TOP_PAGES)))
        record(command=argv, exit_code=result.returncode, stdout=result.stdout, stderr=result.stderr)
        if result.returncode:
            raise SystemExit(result.returncode)

    source = directory / "union_input.py"
    ir.emit_module(PagedDecode(dialect="high_level", stage="imported", entry="main").build(), source)
    selected = directory / "selection"
    checkpoint = selected / "ir" / "final.py"
    emission = directory / "emission"
    target = ("--target", "nvidia-sm120", "--topology", "nvidia-rtx5060ti", "--codegen-backend", "triton")
    flagmega("verify", source, "--expect-stage", "imported", "--expect-dialect", "high_level")
    flagmega("compile", "--input", source, *target, "--stop-after", "fuse-regions", "--output", selected)
    flagmega("verify", checkpoint, "--expect-stage", "fuse-regions", "--expect-dialect", "high_level")
    module = ir.load_module(checkpoint)
    candidates = [candidate for point in module.selection_points for candidate in point.candidates
                  if candidate.parameters.get("variant") == "sm120_gqa_decode_fp8_sparse"]
    expected = {"gqa_union_pages", "gqa_union_tok_mask", "gqa_union_ranks", "gqa_union_count"}
    if len(candidates) != 1:
        raise RuntimeError(f"Expected one FP8 sparse candidate, found {len(candidates)}")
    params = candidates[0].parameters
    warps = {name: count for name, _, count in params["native_phase_launch_recipes"]}
    workspaces = {workspace["name"] for workspace in params["workspaces"]}
    if not uses_fp8_union_schedule(params) or not expected <= workspaces or warps["split_k"] != 4:
        raise RuntimeError(f"Packed FP8 selection lost its union schedule: {warps}, {sorted(workspaces)}")
    legacy_phases = tuple((name, recipe, 8 if name == "split_k" else count)
                          for name, recipe, count in params["native_phase_launch_recipes"])
    if not uses_fp8_union_schedule(dict(params, native_phase_launch_recipes=legacy_phases)):
        raise RuntimeError("Expected eight-warp packed checkpoints to retain union support")
    flagmega("resume", "--input", checkpoint, *target, "--emit-source", "--output", emission)
    flagmega("verify", emission / "ir" / "final.py", "--expect-stage", "bufferized_tir",
              "--expect-dialect", "bufferized_tir")
    flagmega("artifact", "verify", emission)
    sources = "\n".join(path.read_text() for path in emission.rglob("program_sources/*.py"))
    if not sources or any(emission.rglob("*.cu")):
        raise RuntimeError("Expected a pure Triton source artifact")
    if not all(f"{name}=" in sources for name in UNION_TYPES):
        raise RuntimeError("The emitted FP8 split phase did not receive the union workspace arguments")
    if not re.search(r"\bgqa_decode_fp8_build_union_pages\(", sources):
        raise RuntimeError("The emitted FP8 split phase lost its fused union builder")
    record(check="FP8 packed union selection and emission", phase_warps=warps, workspaces=sorted(expected))



def exact(torch, name, actual, expected):
    dtype = {1: torch.uint8, 2: torch.int16, 4: torch.int32}[actual.element_size()]
    mismatches = (actual.view(dtype) != expected.view(dtype)).count_nonzero().item()
    record(check=name, bit_mismatches=mismatches)
    if mismatches or (actual.is_floating_point() and not torch.isfinite(actual).all().item()):
        raise AssertionError(f"{name}: {mismatches} bit mismatches or nonfinite output")


def faster(torch, name, candidate, baseline, *, repeats=20):
    graphs = {}
    for label, launch in (("baseline", baseline), ("candidate", candidate)):
        launch()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for _ in range(repeats):
                launch()
        graph.replay()
        graphs[label] = graph
    torch.cuda.synchronize()
    times = {label: [] for label in graphs}
    for order in (("baseline", "candidate"), ("candidate", "baseline")):
        for label in order:
            begin = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            begin.record()
            graphs[label].replay()
            end.record()
            end.synchronize()
            times[label].append(begin.elapsed_time(end) / repeats)
    speedups = [old / new for old, new in zip(times["baseline"], times["candidate"], strict=True)]
    record(check=name, repetitions_per_graph=repeats, ms=times, speedup=speedups)
    return all(value > 1.0 for value in speedups)


def check_gate(torch, width):
    n, k = GATE["N"], GATE["K"]
    routes = width * FANOUT
    weight_bytes = n * (k // 2)
    slot_bytes = triton.cdiv(GATE["UP_OFF"] + weight_bytes + n * (k // 16) + 4, 256) * 256
    bank = torch.randint(0, 256, (routes, slot_bytes), device="cuda", dtype=torch.uint8)
    for offset in (GATE["GATE_OFF"], GATE["UP_OFF"]):
        scale_end = offset + weight_bytes + n * (k // 16)
        bank[:, offset + weight_bytes:scale_end].fill_(0x38)
        bank[:, scale_end:scale_end + 4].view(torch.float32).fill_(0.0625)
    indices = torch.arange(routes, device="cuda", dtype=torch.int32)
    offsets = torch.zeros(385, device="cuda", dtype=torch.int32)
    offsets[:routes] = indices
    offsets[routes] = routes
    offsets[129:129 + routes] = offsets[257:257 + routes] = indices
    bases = indices.to(torch.int64) * slot_bytes + bank.data_ptr()
    source = indices // FANOUT
    activations = torch.randint(0, 256, (width, k // 2), device="cuda", dtype=torch.uint8)
    a_scales = torch.full((width, k // 16), 0x38, device="cuda", dtype=torch.uint8)
    a_global = torch.full((width,), 0.0625, device="cuda")
    bf16 = torch.empty((routes, n), device="cuda", dtype=torch.bfloat16)
    codes = torch.empty((routes, n // 2), device="cuda", dtype=torch.uint8)
    scales = torch.empty((routes, n // 16), device="cuda", dtype=torch.uint8)
    grid = (4 * torch.cuda.get_device_properties(0).multi_processor_count,)

    def launch(bn, stages, tier, quantized):
        compact_gate_up_swiglu_fp4[grid](
            offsets, source, bases, counts[tier], activations, a_scales, a_global, codes if quantized else bf16,
            **dict(GATE, ACT_PRE_SCALE=GATE["ACT_PRE_SCALE"] if quantized else 0.0),
            BN=bn, STAGES=stages, TIER=tier, PDL=False, ActScales=scales if quantized else None,
            tokens=width, num_warps=4, num_stages=stages, maxnreg=128,
        )

    counts = [torch.tensor(count, device="cuda", dtype=torch.int32) for count in ((routes, 0), (0, routes))]
    for tier in (0, 1):
        bf16.fill_(float("nan"))
        launch(32, 3, tier, False)
        ref_bf16 = bf16.clone()
        bf16.fill_(float("nan"))
        launch(64, 2, tier, False)
        exact(torch, f"gate W{width} tier={tier} BF16", bf16, ref_bf16)
        launch(32, 3, tier, True)
        ref_codes, ref_scales = codes.clone(), scales.clone()
        codes.copy_(torch.bitwise_not(ref_codes))
        scales.copy_(torch.bitwise_not(ref_scales))
        launch(64, 2, tier, True)
        exact(torch, f"gate W{width} tier={tier} packed codes", codes, ref_codes)
        exact(torch, f"gate W{width} tier={tier} packed scales", scales, ref_scales)
    return faster(torch, f"resident gate W{width} BN64/S2 vs BN32/S3",
                  partial(launch, 64, 2, 0, True), partial(launch, 32, 3, 0, True))


def kv_cache(torch, capacity, layers):
    blocks = triton.cdiv(capacity, DECODE["PAGE_SIZE"])
    cache = torch.zeros((blocks, layers, 2, DECODE["STORAGE_ROWS"], 512), device="cuda", dtype=torch.uint8)
    for chunk in cache.split(8):
        data = chunk[..., :256, :]
        data.copy_(torch.randn(data.shape, device="cuda").mul_(3).clamp_(-15, 15).to(torch.float8_e4m3fn)
                   .view(torch.uint8))
        scales = chunk[..., 256:, :].view(torch.float16)
        scales.copy_(torch.rand(scales.shape, device="cuda").mul_(0.03).add_(0.04))
    return cache, torch.arange(blocks, device="cuda", dtype=torch.int32)


def decode_buffers(torch, width, output_dtype):
    shape = (SPLITS, width, REDUCE["Q_HEADS"])
    partials = tuple(torch.empty((*shape, *tail), device="cuda", dtype=torch.float32) for tail in ((), (), (256,)))
    output = torch.empty((width, shape[-1], 256), device="cuda", dtype=output_dtype)
    return partials, output


def decode(q, cache, pages, metadata, buffers, warps, *, tree=False, layer=0, union=None):
    width = q.shape[0]
    heads = DECODE["KV_HEADS"]
    groups = triton.cdiv(width, 8)
    sparse = union is not None
    geometry = dict(DECODE, LAYERS=cache.shape[1], BM=64, BN=64, STAGES=1, TREE_VERIFY_ENABLED=tree)
    partials, out = buffers
    if sparse:
        selection = {key: value for key, value in geometry.items() if key not in ("BM", "BN", "STAGES", "SCALE_LOG2")}
        gqa_decode_fp8_select_pages[(width * heads,)](
            q, cache, pages, *metadata, union["selected_pages"], width, layer, **selection,
            SPARSE_DECODE_TOP_PAGES=TOP_PAGES, MAX_PAGES=pages.numel(), num_warps=4,
        )
    gqa_decode_fp8_split_k[(groups * heads * (SPLITS + int(sparse)),)](
        q, cache, pages, *metadata, *partials, width, layer, **geometry, SPLITS=SPLITS,
        SPARSE_DECODE_TOP_PAGES=TOP_PAGES if sparse else 0, num_warps=warps, num_stages=1, **(union or {}),
    )
    if sparse:
        union_buffers = {key: value for key, value in union.items() if key != "selected_pages"}
        gqa_decode_fp8_sparse_split_k[(groups * heads * SPARSE_SPLITS,)](
            q, cache, pages, *metadata, union["selected_pages"], *partials, width, layer,
            **geometry, SPLITS=SPARSE_SPLITS, SPARSE_DECODE_TOP_PAGES=TOP_PAGES, num_warps=8, num_stages=1,
            **union_buffers,
        )
    slots, offsets, lengths = metadata
    gqa_decode_fp8_reduce[(width * 128,)](
        *partials, out, width, **REDUCE, slots=slots, offsets=offsets, lengths=lengths,
        TREE_VERIFY_ENABLED=tree, IS_RAGGED=True, SPARSE_SPLITS=SPARSE_SPLITS if sparse else 0, num_warps=4,
    )
    return out


def attention_metadata(torch, base, width, parents=None):
    lengths = [base + width, 0, 0, 0]
    if parents is not None:
        lengths = [base, 0x54524545, parents & 0xFFFFFFFF, parents >> 32]
    slots = torch.arange(base, base + width, device="cuda", dtype=torch.int64)
    offsets = torch.tensor([0, width], device="cuda", dtype=torch.int32)
    lengths = torch.tensor(lengths, device="cuda", dtype=torch.uint32).view(torch.int32)
    return slots, offsets, lengths


def tree_paths(alignment, width):
    if alignment + width <= 64:
        # The Wave 8B parent packing, including its base%64=50 case.
        parents = [-1, 0, 1, 2, 3, 0, 5, 4]
    else:
        # Compacting a path must preserve its split-K tile membership. Keep a
        # chain through the boundary and branch within the following tile.
        parents = list(range(-1, width - 1))
        boundary = 64 - alignment
        if boundary < width - 1:
            parents[-1] -= 1
    paths = []
    for token in range(width):
        route = []
        ancestor = token
        while ancestor >= 0:
            route.append(ancestor)
            ancestor = parents[ancestor]
        paths.append(route[::-1])
    packed = sum(parent << (4 * token) for token, parent in enumerate(parents) if token)
    return packed, paths


def check_tree(torch):
    width = 8
    cache, pages = kv_cache(torch, 2048 + 64 + width, 1)
    scratch = cache.clone()
    q = torch.randn((width, 16, 256), device="cuda", dtype=torch.bfloat16)
    tree_buffers = decode_buffers(torch, width, torch.float32)
    serial_buffers = decode_buffers(torch, 1, torch.float32)
    expected = torch.empty_like(tree_buffers[1])
    failures = []
    for alignment in range(64):
        base = 2048 + alignment
        parents, paths = tree_paths(alignment, width)
        meta = attention_metadata(torch, base, width, parents)
        actual = decode(q, cache, pages, meta, tree_buffers, 4, tree=True)
        page, row = divmod(base, 256)
        cache_scales = cache[page, 0, :, 256:].view(torch.float16).reshape(2, 256, 2)
        scratch_scales = scratch[page, 0, :, 256:].view(torch.float16).reshape(2, 256, 2)
        for token, route in enumerate(paths):
            for position, node in enumerate(route):
                scratch[page, 0, :, row + position].copy_(cache[page, 0, :, row + node])
                scratch_scales[:, row + position].copy_(cache_scales[:, row + node])
            single = attention_metadata(torch, base + len(route) - 1, 1)
            expected[token:token + 1].copy_(
                decode(q[token:token + 1], scratch, pages, single, serial_buffers, 4),
            )
        diff = (actual - expected).abs().max().item()
        bf16_bits = (actual.to(torch.bfloat16).view(torch.int16) != expected.to(torch.bfloat16).view(torch.int16))
        mismatches = bf16_bits.count_nonzero().item()
        passed = torch.isfinite(actual).all().item() and torch.isfinite(expected).all().item()
        passed &= diff <= 1e-6 or mismatches == 0
        record(check="tree W8 serial path parity", base_mod_64=alignment, max_abs_diff=diff,
               bf16_mismatches=mismatches, passed=bool(passed))
        if not passed:
            failures.append(alignment)
    if failures:
        raise AssertionError(f"FP8 tree parity failed for base%64 in {failures}")


def time_attention(torch, cache, pages, context, width):
    q = torch.randn((width, 16, 256), device="cuda", dtype=torch.bfloat16)
    meta = attention_metadata(torch, context - width, width)
    buffers = decode_buffers(torch, width, torch.bfloat16)

    def launch(warps):
        for layer in range(DECODE["LAYERS"]):
            decode(q, cache, pages, meta, buffers, warps, layer=layer)

    label = f"FP8 split and reduce P{context} W{width} 10 layers, 4 vs 8 warps"
    for layer in range(DECODE["LAYERS"]):
        expected = decode(q, cache, pages, meta, buffers, 8, layer=layer).clone()
        actual = decode(q, cache, pages, meta, buffers, 4, layer=layer)
        # The four-warp kernel keeps a FP16 carry between FP32 PV dots.
        torch.testing.assert_close(actual.float(), expected.float(), atol=2e-4, rtol=2e-2)
        record(check=label, layer=layer, max_abs_diff=(actual.float() - expected.float()).abs().max().item())
    return faster(torch, label, partial(launch, 4), partial(launch, 8))


def check_attention(torch):
    speed = []
    for context in (8192, 32768):
        cache, pages = kv_cache(torch, context, DECODE["LAYERS"])
        speed.extend(time_attention(torch, cache, pages, context, width) for width in (1, 8))
    return all(speed)


def check_union(torch):
    width = 8
    cache, pages = kv_cache(torch, 32768 + width, 1)
    q = torch.randn((width, 16, 256), device="cuda", dtype=torch.bfloat16)
    buffers = decode_buffers(torch, width, torch.bfloat16)
    heads = DECODE["KV_HEADS"]
    union = {
        "selected_pages": torch.empty((width, heads, TOP_PAGES), device="cuda", dtype=torch.int32),
        "union_pages": torch.zeros((heads, 256), device="cuda", dtype=torch.int32),
        "union_tok_mask": torch.zeros((heads, 256, 2), device="cuda", dtype=torch.uint8),
        "union_ranks": torch.zeros((heads, 256, 2), device="cuda", dtype=torch.uint8),
        "union_count": torch.zeros(heads, device="cuda", dtype=torch.int32),
    }
    for parents in (None, 0x43032100):
        tree = parents is not None
        meta = attention_metadata(torch, 32768, width, parents)
        for values in union.values():
            values.zero_()
        expected = decode(q, cache, pages, meta, buffers, 8, union=union, tree=tree).clone()
        schedule = {name: value.clone() for name, value in union.items()}
        for values in union.values():
            values.zero_()
        actual = decode(q, cache, pages, meta, buffers, 4, union=union, tree=tree)
        exact(torch, f"packed sparse output tree={tree}", actual, expected)
        for name in union:
            exact(torch, f"packed sparse {name} tree={tree}", union[name], schedule[name])
        if not union["union_count"].gt(0).all().item():
            raise AssertionError("Expected the dense split extra CTAs to build a nonempty union")


def gdn_metadata(torch, layers, trace_tokens):
    conv_elements = layers * trace_tokens * 8192
    records = layers * trace_tokens * 32
    alignment = triton.next_power_of_2(conv_elements)
    arena = torch.empty(alignment + 2 * conv_elements + 2 * records + 8, device="cuda", dtype=torch.float32)
    # Match _tree_meta_ptr's recovery of the pool base from any layer slice.
    start = (-arena.data_ptr() // 4) % alignment + 2 * conv_elements
    decay = arena[start:start + records].view(layers, trace_tokens, 32)
    markers = arena[start + records:start + 2 * records].view_as(decay)
    meta = arena[start + 2 * records:start + 2 * records + 8].view(torch.int32)
    return decay, markers, meta


def check_gdn(torch, width, trace_tokens):
    from flagmega.ir.schemas.states.speculative_verify import VERIFY_TRACE_LAYOUT

    layers = VERIFY_TRACE_LAYOUT["gdn_trace_decay"][0][0]
    heads = GDN["HEADS"]
    state = torch.empty((layers, heads, 128, 128), device="cuda")
    key = torch.empty((layers, trace_tokens, heads, 128), device="cuda")
    delta = torch.empty_like(key)
    decay, markers, meta = gdn_metadata(torch, layers, trace_tokens)
    out = torch.empty((layers, width, heads, 128), device="cuda", dtype=torch.bfloat16)
    state_seed = torch.randn_like(state).mul_(0.01)
    key_seed = torch.randn_like(key).mul_(0.05)
    delta_seed = torch.randn_like(delta).mul_(0.1)
    decay_seed = torch.rand_like(decay).mul_(0.2).add_(0.8)
    inputs = [torch.randn(shape, device="cuda", dtype=torch.bfloat16) for shape in (
        (layers, width, 8192), (layers, width, 4096), (layers, width, heads), (layers, width, heads),
        (layers, heads), (layers, heads), (layers, 128),
    )]

    def prepare(parents, accepted_path, keep):
        state.copy_(state_seed)
        key.copy_(key_seed)
        delta.copy_(delta_seed)
        decay.copy_(decay_seed)
        out.fill_(float("nan"))
        markers.zero_()
        markers[:, 0].fill_(-keep)
        header = (0, 0x54524545 if parents else 0, parents, 0, 0, 0, accepted_path, 0)
        meta.copy_(torch.tensor(header, device="cuda", dtype=torch.int32))

    def launch(vector, indices):
        for layer in indices:
            sm120_verify_scan_head[(heads,)](
                *(tensor[layer] for tensor in inputs), state[layer], key[layer], delta[layer], decay[layer], out[layer],
                width, **GDN, TRACE_TOKENS=trace_tokens, LAZY_GDN=True, TREE_METADATA=True,
                VECTOR_QKV=vector, num_warps=8, num_stages=1,
            )

    # Check both ends of the metadata arena with a pending linear or tree commit.
    indices = [0, layers - 1]
    for parents, accepted_path, keep in ((0, 0, 0), (0, 0, 3), (0x45032100, 0x410, 3)):
        prepare(parents, accepted_path, keep)
        launch(False, indices)
        outputs = {"output": out, "committed state": state, "key trace": key, "delta trace": delta,
                   "decay trace": decay, "pending markers": markers}
        expected = {name: data[indices] for name, data in outputs.items()}
        expected_header = meta.clone()
        prepare(parents, accepted_path, keep)
        launch(True, indices)
        label = f"GDN W{width} trace{trace_tokens} tree={bool(parents)} keep={keep}"
        for name, data in outputs.items():
            exact(torch, f"{label} {name}", data[indices], expected[name])
        exact(torch, f"{label} metadata", meta, expected_header)
    if trace_tokens != 8:
        return True
    prepare(0, 0, 0)
    return faster(torch, f"GDN W{width} {layers} linear layers, BF16x4 vs scalar loads",
                  partial(launch, True, range(layers)), partial(launch, False, range(layers)))


def gpu_validation():
    import torch

    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        raise SystemExit("GPU validation requires a visible SM120 device")
    git = ["git", "rev-parse", "HEAD"]
    revision = command(git).stdout.strip()
    flagtree_root = Path(triton.__file__).resolve().parent
    flagtree_repo = subprocess.run(["git", "-C", str(flagtree_root), "rev-parse", "HEAD"],
                                   capture_output=True, text=True)
    record(gpu=torch.cuda.get_device_name(), pytorch=torch.__version__, triton=triton.__version__,
           flagtree=flagtree_repo.stdout.strip() or getattr(triton, "__git_revision__", None),
           flagmega=revision, seed=8, timing="CUDA graph event milliseconds per synthetic kernel sequence")
    torch.manual_seed(8)
    check_tree(torch)
    check_union(torch)
    timings = [check_gate(torch, width) for width in (4, 8)]
    timings.append(check_attention(torch))
    timings.extend(check_gdn(torch, width, trace) for width in (4, 8) for trace in (8, 16))
    if not all(timings):
        raise SystemExit("At least one Wave 9B timing pair failed to show a speedup")

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true", help="Compile and audit SM120a resources on the CPU")
    args = parser.parse_args()
    if args.offline:
        if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
            parser.error("--offline requires CUDA_VISIBLE_DEVICES=''")
        with tempfile.TemporaryDirectory(prefix="g009-wave9b-") as directory:
            verify_union_emission(Path(directory))
            offline_audit(Path(directory))
    else:
        gpu_validation()


if __name__ == "__main__":
    main()
