#!/usr/bin/env python3
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Run Wave 7A parity, CUDA-graph timing and SM120 resource gates."""

import argparse
from contextlib import ExitStack
from functools import partial
import hashlib
import gc
import json
import os
from pathlib import Path
import subprocess
import traceback
from threading import Event, Thread
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

import torch
import triton
import triton.language as tl
from verify_g004_wave4a import DEVICE, resources, spill_free, time_twice
from verify_g006_wave6a import ASSETS, check_static, read_head_weights, verify_artifact

from flagmega.compiler.ops.matmul.codegen.triton.kernels.platforms.nvidia.sm120 import dspark_head
from flagmega.compiler.ops.moe.codegen.triton.kernels.portable.bank_clock_cache import (
    _clock_bank_resolve_serial,
    clock_bank_resolve,
)
from flagmega.compiler.ops.recurrent.codegen.triton.kernels.platforms.nvidia.sm120 import (
    gdn_chunked_wy,
    verify_recurrent,
)
from flagmega.runtime import load
from flagmega.runtime.host_staged import dspark_head as packed_head
from flagmega.runtime.host_staged import verify_head, verify_state
from flagmega.serving.speculative.dflash2_speculative import DFlash2SpeculativeSession, _pack_slots, _walk_verified_tree
from flagmega.serving.speculative.draft_policy import DraftPolicy
from flagmega.serving.speculative.dspark_head import load_dspark_head
from flagmega.serving.speculative.drafter_config import CompiledDrafterConfig

EXAMPLE = Path(__file__).resolve().parents[2]


@triton.jit(do_not_specialize=["tokens"])
def clock_fixture(offsets, routes, descriptors, outputs, misses, tokens, LEGACY: tl.constexpr):
    layer = tl.program_id(0)
    resolve: tl.constexpr = _clock_bank_resolve_serial if LEGACY else clock_bank_resolve
    resolve(offsets, routes + layer * tokens * 8, descriptors, outputs + layer * tokens * 8, misses + layer * tokens * 8,
            tokens, layer, 40, 256, 8, 8, 1, 8, 1, 8, 1)


def check_clock(_args):
    layers, experts, slots, stride = 40, 256, 32, 274
    descriptors = torch.zeros((layers, 18), device=DEVICE, dtype=torch.int64)
    descriptors[:, 2] = torch.arange(layers, device=DEVICE) * 100000
    descriptors[:, 4] = descriptors[:, 2] + 200000
    records, failures = {}, []
    for width in (1, 4, 8):
        for missing, active_slots in ((0, slots), (1, slots), (4, slots), (4, 2), (4, 0)):
            offsets = torch.full((2 * layers * experts + 1 + layers * stride,), -1, device=DEVICE, dtype=torch.int64)
            entries = offsets[:2 * layers * experts].view(layers, experts, 2)
            entries[:, :160, 0] = torch.arange(160, device=DEVICE) * 512
            entries[:, :, 1] = torch.arange(experts, device=DEVICE) * 1024
            cache = offsets[2 * layers * experts + 1:].view(layers, stride)
            cache[:, :10].zero_()
            cache[:, 0] = active_slots
            cache[:, 2] = max(0, active_slots - 2)
            cache[:, 6] = 0x55
            cache[:, 10:10 + slots] = torch.arange(64, 64 + slots, device=DEVICE)
            routes = (64 + torch.arange(layers * width * 8, device=DEVICE).view(layers, -1) % 96).int()
            # Include repeated cold experts, interleaved hits and pinned slots.
            if missing:
                cold = torch.tensor([190, 191, 190, 192], device=DEVICE, dtype=torch.int32)
                routes[:, ::2][:, :missing] = cold[:missing]
            baseline, candidate = offsets.clone(), offsets.clone()
            expected, actual = torch.empty_like(routes, dtype=torch.int64), torch.empty_like(routes, dtype=torch.int64)
            expected_miss, actual_miss = torch.empty_like(expected), torch.empty_like(actual)
            args = (routes, descriptors)
            before = partial(clock_fixture[(40,)], baseline, *args, expected, expected_miss, width, True, num_warps=4)
            after = partial(clock_fixture[(40,)], candidate, *args, actual, actual_miss, width, False, num_warps=4)
            old, new = before(), after()
            torch.cuda.synchronize()
            key = f"T{width}_cold{missing}_slots{active_slots}"
            matched = all(torch.equal(a, b) for a, b in
                          ((baseline, candidate), (expected, actual), (expected_miss, actual_miss)))
            audit = resources(new)
            records[key] = {"exact": matched, "candidate": audit, "baseline": resources(old)}
            if not matched or not spill_free(audit) or audit["REG"] > 64:
                failures.append(f"CLOCK parity or resource budget {key}")
            if missing == 0 and matched:
                # Packaged routing issues one layer at a time. Capture 40 launches,
                # each with the same number of active CTAs as one packaged layer.
                def stack(legacy, state, output, miss, t=width, ids=routes):
                    for layer in range(layers):
                        kernel = _clock_bank_resolve_serial if legacy else clock_bank_resolve
                        kernel[(1,)](state, ids[layer], descriptors, output[layer], miss[layer],
                                     t, layer, layers, experts, 8, 8, 1, 8, 1, 8, 1, num_warps=4)
                record = records[key]
                record["baseline_ms"] = time_twice(partial(stack, True, baseline, expected, expected_miss), repeats=30)
                record["candidate_ms"] = time_twice(partial(stack, False, candidate, actual, actual_miss), repeats=30)
                limit = {4: 0.065, 8: 0.080}.get(width)
                if limit and max(record["candidate_ms"]) > limit:
                    failures.append(f"CLOCK 40L CUDA-graph latency {key}")
    return records, failures


def _timed_head(argmax, hidden, output, *, vector):
    launches, kernels = [], {}
    launch = verify_head.launch_helper_kernel

    def record(symbol, loader, grid, arguments, options, **kwargs):
        if symbol.endswith(".screen4_dp4a_m8"):
            arguments = (*arguments[:11], 32 if vector else arguments[11], *arguments[12:-1], vector)
            launches.append(partial(launch, symbol, loader, grid, arguments, options, **kwargs))
        compiled = launch(symbol, loader, grid, arguments, options, **kwargs)
        kernels[symbol] = compiled
        return compiled

    def run():
        with patch.object(verify_head, "launch_helper_kernel", record):
            argmax(hidden, None, output)

    run()
    actual = output.cpu()
    screen = launches[0]
    return actual, run, screen, kernels


def check_screen(args):
    verify_artifact(args.target)
    weights = read_head_weights(args.target)
    argmax, logits = verify_head.bind_sm120_dp4a3_verify_head(*weights, max_tokens=8)
    rows = torch.randn((8, weights[0].shape[1]), device=DEVICE, dtype=torch.bfloat16)
    expected = logits(rows).argmax(1).cpu()
    records, failures = {}, []
    for width in (2, 4, 8):
        out = torch.empty(width, device=DEVICE, dtype=torch.int32)
        old, old_call, old_screen, _ = _timed_head(argmax, rows[:width], out, vector=False)
        new, new_call, screen, compiled = _timed_head(argmax, rows[:width], out, vector=True)
        audit = {name.rsplit(".", 1)[-1]: resources(kernel) for name, kernel in compiled.items()}
        exact = torch.equal(old, new) and torch.equal(expected[:width], new)
        records[width] = {"exact": exact, "resources": audit}
        if not exact or not all(map(spill_free, audit.values())):
            failures.append(f"screen4 T={width} argmax or spills")
        if exact:
            records[width].update(
                baseline_ms=time_twice(old_call, repeats=30), candidate_ms=time_twice(new_call, repeats=30),
                baseline_screen_ms=time_twice(old_screen, repeats=30), screen_ms=time_twice(screen, repeats=30),
            )
            limit = {4: 0.63, 8: 0.68}.get(width)
            if limit and max(records[width]["screen_ms"]) > limit:
                failures.append(f"screen4 T={width} latency")
    return records, failures


def _vocab_environment(size):
    suffix = "64k_v2" if size == 64 else "96k"
    return {"FLAGMEGA_DSPARK_DRAFT_VOCAB_SIZE": str(size * 1024),
            "FLAGMEGA_DSPARK_DRAFT_VOCAB_PATH": str(ASSETS / f"draft_vocab_{suffix}.pt")}


def check_dspark(args):
    verify_artifact(args.target)
    verify_artifact(args.drafter / "draft")
    weights = read_head_weights(args.target)
    manifest = json.loads((args.drafter / "draft/artifact.json").read_text())
    config = CompiledDrafterConfig.from_source(manifest["metadata"]["dflash2_config"])
    records, failures = {}, []
    for size in (64, 96):
        with patch.dict(os.environ, _vocab_environment(size)):
            head = load_dspark_head(args.drafter, config, torch.device(DEVICE), verify_head_weights=lambda: weights)
        fixture = torch.load(args.hidden, weights_only=True, map_location="cpu") if args.hidden else None
        hidden = (fixture["hidden"][0] if fixture else torch.randn(head.rows, head.width)).to(DEVICE, torch.bfloat16)
        head.bind_hidden(hidden)
        head.anchor.fill_(int(fixture["anchors"][0]) if fixture else 123)
        launch = packed_head.launch_helper_kernel
        kernels = {}

        def record(symbol, *arguments, launch=launch, kernels=kernels, **kwargs):
            compiled = launch(symbol, *arguments, **kwargs)
            kernels[symbol] = compiled
            return compiled

        with patch.object(packed_head, "launch_helper_kernel", record):
            head._screen()
            head._pick_shortlist_step(0)
            ids = head.cand_short_ids.cpu().tolist()
            scores = head.cand_score.cpu().tolist()
            full_ids = head.draft_vocab_ids.cpu().tolist()
            selected = sorted(range(len(scores)), key=lambda i: (-scores[i], full_ids[ids[i]]))[:32]
            select = torch.tensor(selected, dtype=torch.int64, device=DEVICE)
            short = head.cand_short_ids[select]
            exact = torch.empty(32, dtype=torch.float32, device=DEVICE)
            refined = torch.empty_like(short)
            dspark_head.refine_head[(8,)](
                hidden, *head.planes, head.scales, short, exact, head.vocab, head.width, 0,
                head.draft_vocab_ids, refined, head.joint_conf, head.draft_vocab_size, head.conf_threshold, 32,
                num_warps=4,
            )
            values = exact + head.cand_bonus[select]
            reference = sorted(zip(refined.tolist(), values.tolist(), strict=True), key=lambda item: (-item[1], item[0]))
            expected_ids = [token for token, _ in reference[:4]]
            actual_ids = head.top4_ids[0].tolist()
            current = head.confidences[0]
            mass = torch.exp(values - values.max()).sum()
            top_values = torch.tensor([value for _, value in reference[:4]], device=DEVICE)
            expected_probs = torch.exp(top_values - top_values[0]) * torch.minimum(current, mass.reciprocal())
            probs_match = torch.allclose(expected_probs, head.top4_probs[0], rtol=2e-6, atol=1e-8)
            matched = actual_ids == expected_ids and probs_match and int(head.output_ids[0]) == expected_ids[0]
            head._walk()
        usage = {name.rsplit(".", 1)[-1]: resources(kernel) for name, kernel in kernels.items()}
        records[size] = {"top4_exact": matched, "resources": usage}
        if not matched or not all(map(spill_free, usage.values())):
            failures.append(f"DSpark {size}K top-four or spills")
        if matched:
            measured = records[size]["ms"] = time_twice(head._walk, repeats=40)
            if max(measured) > {64: 0.40, 96: 0.52}[size]:
                failures.append(f"DSpark {size}K latency")
        if head.enable_tree():
            # Force low confidence while keeping the actual shared head and
            # Markov matrices. A sibling extension uses existing coarse row 1.
            head.hidden_confidence[0].zero_()
            head.confidence_markov.zero_()
            kernels.clear()
            with patch.object(packed_head, "launch_helper_kernel", record):
                head._pick_shortlist_step(0)
                head._pick_shortlist_step(1, 0, 1, head.branch_ids[0:1])
            branch = head.branch_ids[0].cpu()
            probability = float(branch[1:].view(torch.float32)[0])
            valid = 0 <= int(branch[0]) < head.vocab and 0.0 < probability <= 1.0
            audit = {name: resources(kernel) for name, kernel in kernels.items()}
            records[size]["secondary_expansion"] = {"valid": valid, "probability": probability, "resources": audit}
            if not valid or not all(map(spill_free, audit.values())):
                failures.append(f"DSpark {size}K secondary branch or spills")
    return records, failures


def _tree_words(parents):
    depths = [0]
    for parent in parents[1:]:
        depths.append(depths[parent] + 1)
    p, d = _pack_slots(parents), _pack_slots(depths)
    return torch.tensor([0, 0x54524545, p & 0xffffffff, p >> 32, d & 0xffffffff, d >> 32, 0, 0],
                        dtype=torch.int64, device=DEVICE).int()


def check_tree(_args):
    width, heads, key_heads, channels = 8, 32, 16, 8192
    layer = 29
    trace = verify_state.VerifyTraceArena(DEVICE, tokens=width, has_index=False, has_ple=False)
    serial = verify_state.VerifyTraceArena(DEVICE, tokens=width, has_index=False, has_ple=False)
    raw = torch.randn((width, channels), dtype=torch.bfloat16, device=DEVICE) / 4
    weight = torch.randn((channels, 4), dtype=torch.bfloat16, device=DEVICE) / 4
    initial_history = torch.randn((3, channels), dtype=torch.bfloat16, device=DEVICE) / 4
    shape = (30, 3, channels)
    history = torch.zeros(shape, dtype=torch.bfloat16, device=DEVICE)
    initial_state = torch.randn((heads, 128, 128), dtype=torch.float32, device=DEVICE) / 16
    state = torch.zeros((30, heads, 128, 128), dtype=torch.float32, device=DEVICE)
    z = torch.randn((width, heads, 128), dtype=torch.bfloat16, device=DEVICE)
    a, b = (torch.randn((width, heads), dtype=torch.bfloat16, device=DEVICE) for _ in range(2))
    rate, bias, gamma = (torch.randn(n, device=DEVICE) for n in (heads, heads, 128))
    conv, result = torch.empty_like(raw), torch.empty_like(z)
    one_conv, one_result = torch.empty_like(conv[:1]), torch.empty_like(result[:1])

    def convolve(history, raw, out, arena, tokens):
        return verify_recurrent._verify_conv[(channels // 64, 1)](
            history, raw, weight, out, arena.gdn_conv_qkv[layer], 0, (0, channels), (0, channels),
            1, channels, True, True, True, tokens, width, num_warps=4,
        )

    def scan(input_state, conv, i, count, out, arena, tree):
        return gdn_chunked_wy.sm120_verify_scan_head[(heads,)](
            conv, z[i:i + count], b[i:i + count], a[i:i + count], rate, bias, gamma, input_state,
            arena.gdn_trace_k[layer], arena.gdn_trace_delta[layer], arena.gdn_trace_decay[layer], out,
            count, heads, key_heads, channels, tl.bfloat16, tl.bfloat16, tl.bfloat16, True, True,
            True, True, True, False, 1e-5, 1e-6, width, False, tree, num_warps=8,
        )

    # The serial arena keeps a zero magic word and takes the plain T=1 path.
    # Non-identity block table and a page crossing test both address calculations.
    paged = SimpleNamespace(
        kv_caches=torch.randint(256, (3, 10, 2, 258, 2, 256), device=DEVICE, dtype=torch.uint8),
        seq_lens=torch.tensor([254], device=DEVICE, dtype=torch.int32),
        block_table=torch.tensor([1, 0, 2], device=DEVICE, dtype=torch.int32),
        config=SimpleNamespace(num_layers=10, num_kv_heads=2, head_dim=256, block_size=256, kv_quant="fp8_e4m3"),
    )
    initial_cache = paged.kv_caches.clone()
    trace.gdn_trace_decay.fill_(1)
    trace.gdn_trace_k.zero_()
    trace.gdn_trace_delta.zero_()
    trace.gdn_conv_qkv.zero_()
    records, failures = {}, []
    for label, parents in {
        "two_branch": (0, 0, 1, 2, 0, 4, 5, 6),
        "three_branch": (0, 0, 1, 0, 3, 4, 0, 6),
    }.items():
        trace.tree_meta.copy_(_tree_words(parents))
        history[layer].copy_(initial_history)
        state[layer].copy_(initial_state)
        conv_kernel = convolve(history[layer], raw, conv, trace, width)
        scan_kernel = scan(state[layer], conv, 0, width, result, trace, True)
        previous_histories, previous_states = [], []
        conv_match, scan_match, trace_match = True, True, True
        for i, parent in enumerate(parents):
            h = previous_histories[parent] if i else initial_history
            ss = (previous_states[parent] if i else initial_state).clone()
            convolve(h, raw[i:i + 1], one_conv, serial, 1)
            scan(ss, one_conv, i, 1, one_result, serial, True)
            conv_match &= torch.equal(one_conv[0], conv[i])
            scan_match &= torch.equal(one_result[0], result[i])
            trace_match &= all(torch.equal(getattr(trace, name)[layer, i], getattr(serial, name)[layer, 0])
                               for name in ("gdn_trace_k", "gdn_trace_delta", "gdn_trace_decay"))
            previous_histories.append(torch.cat((h[1:], raw[i:i + 1])))
            verify_state._load_flush_pending_gdn_kernel()[(32,)](
                ss, serial.gdn_trace_k[layer], serial.gdn_trace_delta[layer], serial.gdn_trace_decay[layer],
                1, width, num_warps=8,
            )
            previous_states.append(ss)

        leaves = [i for i in range(1, width) if i not in parents[1:]]
        paths, commit_kernels = [], {}
        for leaf in leaves:
            path = [leaf]
            while path[0] != 0:
                path.insert(0, parents[path[0]])
            keep = len(path)
            state[layer].copy_(initial_state)
            history[layer].copy_(initial_history)
            paged.kv_caches.copy_(initial_cache)
            paged.seq_lens.fill_(254)

            original_launch = verify_state.launch_helper_kernel

            def record(symbol, *arguments, original_launch=original_launch, commit_kernels=commit_kernels, **kwargs):
                launch = original_launch(symbol, *arguments, **kwargs)
                commit_kernels[symbol] = launch
                return launch

            with patch.object(verify_state, "launch_helper_kernel", record):
                verify_state.verify_commit_fused_960cta(
                    state, history, None, paged.seq_lens, None, None, None, None, trace, n_keep=keep,
                    has_index=False, has_ple=False, accept_path_packed=_pack_slots(path), paged=paged,
                )
            kv_match = True
            for index, slot in enumerate(path):
                dst, src = 254 + index, 254 + slot
                dpage, spage = [1, 0][dst // 256], [1, 0][src // 256]
                drow, srow = dst % 256, src % 256
                codes = torch.equal(paged.kv_caches[dpage, :, :, drow], initial_cache[spage, :, :, srow])
                dst_scales = paged.kv_caches[dpage, :, :, 256:].flatten(2)[..., drow * 4:drow * 4 + 4]
                src_scales = initial_cache[spage, :, :, 256:].flatten(2)[..., srow * 4:srow * 4 + 4]
                kv_match &= codes and torch.equal(dst_scales, src_scales)
            walked, accepted = _walk_verified_tree(
                list(range(1, width)), parents[1:],
                [path[path.index(i) + 1] if i in path[:-1] else 99 for i in range(width)],
            )
            paths.append({"slots": path, "conv": torch.equal(history[layer], previous_histories[leaf]),
                          "state": torch.equal(state[layer], previous_states[leaf]), "kv": kv_match,
                          "state_max_abs": float((state[layer] - previous_states[leaf]).abs().max()),
                          "walk": accepted == path and walked == [*path[1:], 99],
                          "length": int(paged.seq_lens) == 254 + keep})
        usage = {"conv": resources(conv_kernel), "scan": resources(scan_kernel)}
        usage.update({name: resources(kernel) for name, kernel in commit_kernels.items()})
        records[label] = {"conv_exact": conv_match, "scan_exact": scan_match, "trace_exact": trace_match, "paths": paths, "resources": usage}
        if (not conv_match or not scan_match or not trace_match or not all(map(spill_free, usage.values()))
                or not all(all(value for name, value in path.items() if name not in ("slots", "state_max_abs")) for path in paths)):
            failures.append(f"{label} GDN/conv/KV tree parity or spills")
    policy = DraftPolicy(max_width=8)
    tokens, parents, depths = policy.choose_tree(
        [10, 11, 12, 13], [0.72, 0.45, 0.05, 0.02],
        [[10, 20, 30, 40], [11, 50, 60, 70]],
        [[0.70, 0.21, 0.06, 0.02], [0.40, 0.30, 0.12, 0.08]],
        [(21, 0.7), (31, 0.6), (-1, 0.0)], 5,
    )
    records["policy"] = {"tokens": tokens, "parents": parents, "depths": depths}
    if 20 not in tokens or parents == list(range(len(tokens))) or len(tokens) > 4:
        failures.append("DraftPolicy did not choose the higher-probability sibling within its budget")
    return records, failures


def _cuda_memory_used():
    result = subprocess.check_output(
        ["nvidia-smi", "--id=0", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True,
    )
    return int(result.strip())


def _cache_counts(runtime):
    from flagmega.runtime.offload.expert_cache import CACHE_HEADER, HITS, MAX_SLOTS, MISSES

    decode = runtime.bucket_runtime(runtime._small_t_bucket_id)
    bank = decode._expert_bank
    if bank is None or bank.nvfp4 is None:
        return None
    layout = bank.nvfp4
    table = next(decode._pool_values[pool["name"]] for pool in decode.runtime_binding["pools"]
                 if pool["storage"] == "expert_offsets")
    start = 2 * layout.num_layers * layout.num_experts + 1
    stride = CACHE_HEADER + MAX_SLOTS + layout.top_k
    if table.untyped_storage().nbytes() < (start + layout.num_layers * stride) * 8:
        return None
    entries = table.as_strided((layout.num_layers, stride), (stride, 1), start).cpu()
    return int(entries[:, HITS].sum()), int(entries[:, MISSES].sum())


def _legacy_draft_head(head):
    """Reinstate the g006 256-row tile and refine all tile survivors."""
    size, width = head.draft_vocab_size, head.width
    k = head.candidates
    exact = torch.empty(k, device=DEVICE, dtype=torch.float32)
    full = torch.empty(k, device=DEVICE, dtype=torch.int32)

    def walk():
        for step in range(head.rows):
            head._launch(
                "screen_markov_top2_early_exit", (head.markov_tiles,),
                (*head.markov1, *head.markov2, head.coarse, head.anchor, head.output_ids,
                 head.cand_short_ids, head.cand_bonus, head.hidden_confidence, head.confidence_markov,
                 head.confidences, head.joint_conf, size, head.rank, 256, step, head.conf_threshold),
            )
            head._launch(
                "refine_head", (triton.cdiv(k, 4),),
                (head.hidden, *head.planes, head.scales, head.cand_short_ids, exact, head.vocab,
                 width, step, head.draft_vocab_ids, full, head.joint_conf, size, head.conf_threshold, k),
            )
            head._launch(
                "pick_shortlist_markov", (1,),
                (full, exact, head.cand_bonus, head.output_ids, head.confidences, head.joint_conf,
                 k, step, head.conf_threshold),
            )
    head._walk_shortlist = walk


def _measure_e2e_round(session, runtime, prompt, state, *, capture_cache=False, legacy=False):
    timings, max_used, before = [], [_cuda_memory_used()], None
    original = runtime._run_verify_head
    stop = Event()

    def sample_memory():
        while not stop.wait(0.15):
            max_used.append(_cuda_memory_used())

    def snapshot():
        nonlocal before
        before = _cache_counts(runtime)

    def head(transaction, *arguments, **kwargs):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        original(transaction, *arguments, **kwargs)
        end.record()
        timings.append((start, end))
        if legacy:
            session.drafter.commit_after(transaction.taps_ready, session.taps[:transaction.seeds.shape[0]], state.length)

    sampler = Thread(target=sample_memory)
    sampler.start()
    try:
        with ExitStack() as stack:
            stack.enter_context(patch.object(runtime, "_run_verify_head", head))
            if legacy:
                stack.enter_context(patch.object(session, "_commit_draft_taps", lambda *args: 0))
            started = perf_counter()
            result = session.generate(prompt, state, gen_len=128, after_prefill=snapshot if capture_cache else None)
            wall_ms = 1000 * (perf_counter() - started)
        torch.cuda.synchronize()
    finally:
        stop.set()
        sampler.join()
    v_head = sum(start.elapsed_time(end) for start, end in timings) / len(timings)
    stats = {"wall_ms": wall_ms, "v_head_ms": v_head, "peak_used_mib": max(max_used),
             "decode_toks_per_s": 127000 / result["decode_ms"]}
    if before is not None:
        after = _cache_counts(runtime)
        stats["misses_per_round"] = (after[1] - before[1]) / result["rounds"]
    return result, stats


def _benchmark_environment(headroom, baseline):
    return {
        "FLAGMEGA_EXPERT_BANK_MIN_HEADROOM_MIB": "1280" if baseline else str(headroom),
        "FLAGMEGA_PREFILL_FINAL_CLOCK_ADMIT": "0" if baseline else "1",
        "FLAGMEGA_DSPARK_TREE_VERIFY": "0",
        "FLAGMEGA_DSPARK_SHORTLIST_I4": "0" if baseline else "1",
        "FLAGMEGA_VERIFY_HEAD_VECTOR_LOADS": "0",
        "FLAGMEGA_VERIFY_PREFILL_MAX_TOKENS": "19",
        "FLAGMEGA_PREFILL_LOOKAHEAD_THRESHOLD": "4096",
        "FLAGMEGA_PREFILL_MAX_CHUNK_TOKENS": "8192",
        "FLAGMEGA_PREFILL_ADMIT_MAX_TOKENS": "512",
        "FLAGMEGA_PREFILL_CPU_COLD_SHARE": "0",
        "FLAGMEGA_WORKSPACE_SYNC_WARM_SLOTS": (
            "-1" if baseline else os.environ.get("FLAGMEGA_WORKSPACE_SYNC_WARM_SLOTS", "-1")
        ),
        "FLAGMEGA_DFLASH2_ADAPTIVE_WINDOW": "1",
        "FLAGMEGA_DFLASH2_DEFER_COMMIT": "1",
        "FLAGMEGA_DFLASH2_PDL": "1",
        "FLAGMEGA_SMALL_T_CPU_COLD": "0",
        "FLAGMEGA_DSPARK_EARLY_EXIT_CONF": "0.008",
        "FLAGMEGA_EXPERT_PROFILE": str(ASSETS / "minicpm_o55-40x256.prof"),
        "FLAGMEGA_OPT_RDATA_CACHE_DIR": str(ASSETS / "rdata-cache-clean"),
    }


def _plain_references(args, prompts):
    references = {}
    for path in args.reference_tokens:
        payload = json.loads(path.read_text())
        for name, entry in payload.items():
            if name not in prompts:
                continue
            ids = entry if isinstance(entry, list) else entry["token_ids"]
            if len(ids) < 128:
                raise ValueError(f"{path} {name} contains only {len(ids)} reference tokens")
            references[name] = ids[:128]
    return references


def _check_e2e_vocab(args, size):
    prompts = json.loads((EXAMPLE / "dspark/prompts_dspark.json").read_text())
    prompts.update(json.loads((EXAMPLE / "dspark/prompts_longctx.json").read_text()))
    records, failures = {}, []
    legacy = args.baseline
    launch = verify_head.launch_helper_kernel

    def legacy_screen(symbol, loader, grid, arguments, *rest, **kwargs):
        if symbol.endswith(".screen4_dp4a_m8"):
            arguments = (*arguments[:-1], False)
        return launch(symbol, loader, grid, arguments, *rest, **kwargs)

    with ExitStack() as stack:
        stack.enter_context(patch.dict(os.environ, _benchmark_environment(args.headroom, legacy)))
        if legacy:
            stack.enter_context(patch.object(packed_head, "MARKOV_TILE", 256))
            stack.enter_context(patch.object(verify_head, "launch_helper_kernel", legacy_screen))
        runtime = load(args.target, device=DEVICE, trust_verified=True)
        try:
            small = runtime.bucket_runtime(runtime._small_t_bucket_id)
            records["resident_experts_at_load"] = getattr(small, "_resident_expert_count", None)
            state = runtime.create_state()
            logits, token = runtime.create_outputs()
            plain = _plain_references(args, prompts)
            for name in (name for name in args.workload if name not in plain):
                print(f"Generating same-artifact plain reference for {name}", flush=True)
                runtime.reset_state(state, preserve_graphs=True)
                runtime.prefill_into(logits, token, prompts[name], state, require_logits=True)
                if not torch.isfinite(logits).all():
                    raise ValueError(f"{name} has nonfinite plain prefill logits")
                other = torch.empty_like(token)
                ids = [runtime.read_next_token(token, state)]
                for _ in range(127):
                    runtime.run_into(logits, other, token, state, require_logits=False)
                    ids.append(runtime.read_next_token(other, state))
                    token, other = other, token
                plain[name] = ids
            with patch.dict(os.environ, _vocab_environment(size)):
                session = DFlash2SpeculativeSession.load(runtime, args.drafter, max_context=runtime.context_capacity)
            if legacy:
                _legacy_draft_head(session.drafter._dspark_head)
            runs = records["workloads"] = {}
            for name in args.workload:
                print(f"Warming {size}K {name}", flush=True)
                session.reset(state)
                session.warmup(state, prompts[name])
                runs[name] = []
                for _ in range(2):
                    session.reset(state)
                    result, stats = _measure_e2e_round(
                        session, runtime, prompts[name], state, legacy=legacy,
                    )
                    outputs = result.pop("token_ids")
                    parity = sum(a == b for a, b in zip(outputs, plain[name], strict=True))
                    record = {**result, **stats, "matches": parity}
                    runs[name].append(record)
                    print(json.dumps({"vocab_k": size, "workload": name, **record}), flush=True)
                    if parity != 128:
                        failures.append(f"E2E {size}K {name} same-artifact plain greedy parity")
                    if not legacy and (
                        stats["v_head_ms"] > (0.90 if name == "struct" else 0.75)
                        or (name == "p256k" and stats["peak_used_mib"] > 15900)
                        or stats.get("misses_per_round", 0) > {"p8k": 6, "p256k": 18}.get(name, float("inf"))
                    ):
                        failures.append(f"E2E {size}K {name} head latency or peak memory")
                if name in ("p8k", "p256k"):
                    session.reset(state)
                    _, cache_stats = _measure_e2e_round(session, runtime, prompts[name], state,
                                                        capture_cache=True, legacy=legacy)
                    misses = cache_stats.get("misses_per_round")
                    runs[f"{name}_clock"] = cache_stats
                    print(json.dumps({"vocab_k": size, "workload": f"{name}_clock", **cache_stats}), flush=True)
                    if not legacy and (misses is None or misses > {"p8k": 6, "p256k": 18}[name]):
                        failures.append(f"E2E {size}K {name} CLOCK miss rate")
            session.reset(state, preserve_graphs=False)
            del session
            gc.collect()
            torch.cuda.empty_cache()
        except Exception as exc:
            traceback.print_exc()
            failures.append(f"E2E {type(exc).__name__}: {exc}")
        finally:
            runtime.close()
    return records, failures

def check_e2e(args):
    verify_artifact(args.target)
    for role in ("commit", "commit_step", "draft"):
        verify_artifact(args.drafter / role)
    results, failures = {}, []
    for size in args.vocab:
        record, issues = _check_e2e_vocab(args, size)
        results[size] = record
        failures.extend(issues)
        gc.collect()
        torch.cuda.empty_cache()
    return results, failures


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--target", type=Path, default=ASSETS / "artifacts/minicpm-o55-g006")
    parser.add_argument("--drafter", type=Path, default=ASSETS / "artifacts/dspark-drafter-nvfp4-fused")
    parser.add_argument("--hidden", type=Path)
    parser.add_argument("--reference-tokens", type=Path, action="append", default=[],
                        help="Reuse trusted plain greedy tokens generated with the same artifact and prompts.")
    parser.add_argument("--headroom", type=int, default=896)
    parser.add_argument("--baseline", action="store_true", help="Measure the g006 DSpark runtime schedule.")
    parser.add_argument("--vocab", type=int, choices=(64, 96), nargs="+", default=[64, 96])
    parser.add_argument("--workload", nargs="+", default=["conv", "prose", "struct", "p1024", "p8k", "p256k"])
    suites = {"clock": check_clock, "screen": check_screen, "dspark": check_dspark,
              "tree": check_tree, "e2e": check_e2e, "static": lambda _: check_static()}
    parser.add_argument("--suite", choices=suites, nargs="+", default=list(suites))
    args = parser.parse_args()
    if torch.cuda.get_device_capability(DEVICE) != (12, 0):
        parser.error("Expected GPU 0 to be NVIDIA SM120")
    driver = subprocess.check_output(
        ["nvidia-smi", "--id=0", "--query-gpu=driver_version,clocks.max.sm,clocks.max.mem", "--format=csv,noheader"],
        text=True,
    ).strip()
    report = {
        "gpu": torch.cuda.get_device_name(DEVICE), "driver_and_max_clocks": driver,
        "variant": "g006-runtime-baseline" if args.baseline else "wave7a",
        "target": "nvidia-sm120", "target_artifact": str(args.target), "drafter_artifact": str(args.drafter),
        "torch": torch.__version__, "triton": triton.__version__,
        "flagtree_revision": subprocess.check_output(
            ["git", "-C", str(Path(triton.__file__).resolve().parent), "rev-parse", "HEAD"], text=True,
        ).strip(),
        "timing": "two independent CUDA event averages per graph replay or two 128-token greedy generations",
        "manifest_sha256": hashlib.sha256((args.target / "artifact.json").read_bytes()).hexdigest(),
        "e2e_environment": _benchmark_environment(args.headroom, args.baseline),
        "plain_references": [str(path) for path in args.reference_tokens],
        "failures": [],
    }
    torch.manual_seed(707)
    for name in args.suite:
        print(f"Running {name}", flush=True)
        try:
            report[name], failures = suites[name](args)
            report["failures"].extend(failures)
            print(json.dumps(report[name]), flush=True)
        except Exception as exc:
            traceback.print_exc()
            report["failures"].append(f"{name}: {type(exc).__name__}: {exc}")
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        torch.cuda.empty_cache()
    return bool(report["failures"])


if __name__ == "__main__":
    raise SystemExit(main())
