#!/usr/bin/env python3
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Run the g002 Wave 2A numerical and latency gates on an RTX 5060 Ti."""

import argparse
import json
import subprocess
import sys
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import torch
import triton

from flagmega.compiler.ops.moe.codegen.triton.kernels.platforms.nvidia.sm120.nvfp4_moe_compact import (
    compact_gate_up_swiglu_fp4,
    compact_quantize_act_fp4,
)
from flagmega.compiler.ops.moe.codegen.triton.kernels.platforms.nvidia.sm120.nvfp4_moe_prefill import (
    quantize_rows_fp4,
)
from flagmega.runtime import load
from flagmega.runtime.host_staged.verify_head import bind_sm120_dp4a3_verify_head
from flagmega.runtime.offload.expert_cache import TailBorrowController
from flagmega.serving.speculative.dspark_head import DSparkHead

ROOT = Path(__file__).resolve().parents[5]
DEFAULT_VOCAB = Path("/mnt/home-nas/resource/ml/flagmega-minicpm-o55-local/draft_vocab_32k.pt")


def load_head_weights(artifact, device):
    subprocess.run([sys.executable, "-m", "flagmega", "artifact", "verify", str(artifact), "--json"],
                   cwd=ROOT, check=True, stdout=sys.stderr)
    runtime = load(artifact, device=str(device), trust_verified=True)
    try:
        weights = tuple(field.cpu() for field in runtime.verify_head_weights())
    finally:
        runtime.close()
    return tuple(field.to(device) for field in weights)


def verify_head_argmax(weights, hidden_cases):
    argmax, logits = bind_sm120_dp4a3_verify_head(*weights)
    vocab = weights[0].shape[0]
    device = weights[0].device
    output = torch.empty(1, dtype=torch.int32, device=device)
    seeds = torch.tensor([[vocab - 1, 17, -1]], dtype=torch.int32, device=device)
    cases = [hidden_cases[0, :1] * 0, hidden_cases[0, :1] * 64]
    cases.extend(item[:1] for item in hidden_cases)
    for hidden in cases:
        reference = logits(hidden).argmax(dim=-1).to(torch.int32)
        argmax(hidden, None, output)
        torch.testing.assert_close(output, reference, rtol=0, atol=0)
        argmax(hidden, seeds, output)
        torch.testing.assert_close(output, reference, rtol=0, atol=0)
    return {"full_vocab_size": vocab, "exact_argmax_cases": 2 * len(cases)}


def check_dspark(args, weights, hidden_cases):
    vocab, hidden_size = weights[0].shape
    load_options = dict(
        hidden_size=hidden_size, vocab_size=vocab, markov_rank=args.markov_rank,
        enable_confidence_head=True, device=weights[0].device, packed_weights=weights,
        draft_rows=hidden_cases.shape[1],
    )
    with patch.dict("os.environ", FLAGMEGA_DSPARK_DRAFT_VOCAB_SIZE="0"):
        full = DSparkHead.load(args.dspark_assets, **load_options)
    with patch.dict("os.environ", FLAGMEGA_DSPARK_DRAFT_VOCAB_SIZE="32768",
                    FLAGMEGA_DSPARK_DRAFT_VOCAB_PATH=str(args.draft_vocab)):
        short = DSparkHead.load(args.dspark_assets, **load_options)
    assert short.draft_vocab_size == 32768
    assert short.markov2[0].shape[0] == 32768
    vocab_ids = set(short.draft_vocab_ids.tolist())
    outside_anchor = next(token for token in range(vocab - 1, -1, -1) if token not in vocab_ids)
    inputs = [(outside_anchor if i % 2 == 0 else i, hidden) for i, hidden in enumerate(hidden_cases)]
    matched = active_matched = total = active_total = 0
    for anchor, hidden in inputs:
        baseline, _ = full.select(anchor, hidden)
        selected, confidence = short.select(anchor, hidden)
        assert len(selected) == len(baseline) == len(confidence) == hidden_cases.shape[1]
        assert all(0 <= token < vocab and token in vocab_ids for token in selected)
        assert all(0 <= value <= 1 for value in confidence)
        for actual, expected, value in zip(selected, baseline, confidence, strict=True):
            matched += actual == expected
            total += 1
            if value > 0:
                active_matched += actual == expected
                active_total += 1
    assert short._graph is not None, "The shortlist walk failed to capture a CUDA graph."
    durations = []
    for _ in range(2):
        torch.cuda.synchronize(weights[0].device)
        start = perf_counter()
        for i in range(args.rounds):
            short.select(*inputs[i % len(inputs)])
        torch.cuda.synchronize(weights[0].device)
        durations.append((perf_counter() - start) * 1000 / args.rounds)
    return {
        "draft_vocab_size": short.draft_vocab_size,
        "agreement_rate": matched / total,
        "active_step_agreement_rate": active_matched / active_total,
        "active_steps": active_total,
        "draft_steps": total,
        "select_ms_per_round": durations,
        "passed_latency": max(durations) <= 0.40,
    }


class HostBank:
    def __init__(self, payload):
        self.payload = memoryview(payload.numpy())

    def view(self, offset, nbytes):
        return self.payload[offset:offset + nbytes]


class ObservedTailBorrow(TailBorrowController):
    def __init__(self, *args):
        super().__init__(*args)
        self.copies = []

    def _copy_range_async(self, start, end):
        launched = torch.cuda.Event(enable_timing=True)
        launched.record()
        self.copies.append((start, end, launched))
        super()._copy_range_async(start, end)


def check_restore(device):
    slots, slot_bytes = 24, 1 << 20
    host = torch.arange(1, slots + 1, dtype=torch.uint8).repeat_interleave(slot_bytes).pin_memory()
    resident = host.to(device)
    offsets = torch.empty((1, slots, 2), dtype=torch.int64, device=device)
    positions = torch.arange(slots, device=device) * slot_bytes
    offsets[0, :, 0] = positions
    offsets[0, :, 1] = positions
    plan = [(i * slot_bytes, 0, i, i * slot_bytes, i * slot_bytes) for i in range(slots)]
    controller = ObservedTailBorrow(resident, offsets, HostBank(host), slot_bytes, plan)
    controller.borrow_workspace(resident.numel()).zero_()
    counts = torch.zeros((1, slots), dtype=torch.int32, device=device)
    hot = [2, 7, 16]
    counts[0, hot] = 10
    decode_done = torch.cuda.Event(enable_timing=True)
    controller.pause_workspace_restore()
    try:
        with patch.dict("os.environ", FLAGMEGA_WORKSPACE_SYNC_WARM_SLOTS="3"):
            controller.release_workspace_async(route_counts=counts)
        assert offsets[0, :, 0].ge(0).nonzero().flatten().tolist() == hot
        warm_count = len(controller.copies)
        assert warm_count == len(hot)
        assert controller._restore_chunk_slots == 8
        assert resident.view(slots, slot_bytes)[hot, 0].tolist() == [slot + 1 for slot in hot]
        torch.cuda._sleep(2_000_000)
        decode_done.record()
        assert len(controller.copies) == warm_count
    finally:
        controller.resume_workspace_restore()
    worker = controller._restore_thread
    worker.join(timeout=15)
    assert not worker.is_alive(), "Restore worker failed to resume."
    controller.poll_workspace_restore()
    background = controller.copies[warm_count:]
    assert background and all(end - start <= 8 for start, end, _ in background)
    assert all(decode_done.elapsed_time(event) >= 0 for _, _, event in background)
    torch.testing.assert_close(offsets[0, :, 0], positions, rtol=0, atol=0)
    torch.testing.assert_close(resident.cpu(), host, rtol=0, atol=0)
    controller.finish_workspace_restore()
    return {"warm_slots": hot, "restored_slots": slots, "copies_after_decode_event": len(background)}


def _activation_buffers(rows, width, device):
    return (
        torch.empty((rows, width // 2), dtype=torch.uint8, device=device),
        torch.empty((rows, width // 16), dtype=torch.uint8, device=device),
        torch.empty(rows, dtype=torch.float32, device=device),
    )


def check_compact_moe(device):
    width, inter = 2048, 512
    # Each bank component stores e2m1 codes, block-16 e4m3 scales and one FP32 global.
    codes = torch.randint(0, 256, (inter * width // 2,), dtype=torch.uint8, device=device)
    scales = torch.full((inter * width // 16,), 0.5, device=device).to(torch.float8_e4m3fn).view(torch.uint8)
    global_scale = torch.tensor([0.125], dtype=torch.float32, device=device).view(torch.uint8)
    gate = torch.cat((codes, scales, global_scale))
    bank = torch.cat((gate, torch.cat((codes.flip(0), scales, global_scale))))
    bases = torch.tensor([bank.data_ptr(), bank.data_ptr()], dtype=torch.int64, device=device)
    count = torch.ones(2, dtype=torch.int32, device=device)
    offsets = torch.zeros(385, dtype=torch.int32, device=device)
    offsets[257] = 1
    checked = []
    for tokens in (1, 2, 4, 8, 16):
        offsets[1:3] = torch.tensor([tokens, 2 * tokens], dtype=torch.int32, device=device)
        sorted_tokens = torch.arange(tokens, dtype=torch.int32, device=device).repeat(2)
        x = torch.randn((tokens, width), dtype=torch.bfloat16, device=device)
        a = _activation_buffers(tokens, width, device)
        quantize_rows_fp4[(triton.cdiv(tokens, 4),)](x, *a, tokens, width, width)
        bf16 = torch.empty((2 * tokens, inter), dtype=torch.bfloat16, device=device)
        ref = _activation_buffers(2 * tokens, inter, device)
        fused = _activation_buffers(2 * tokens, inter, device)
        for tier in (0, 1):
            common = (offsets, sorted_tokens, bases, count, *a)
            compact_gate_up_swiglu_fp4[(16,)](
                *common, bf16, 0, gate.numel(), inter, width, TIER=tier, PDL=False, num_warps=4,
            )
            compact_quantize_act_fp4[(1,)](
                offsets, count, bf16, *ref, inter, TIER=tier, PDL=False, num_warps=4,
            )
            compact_gate_up_swiglu_fp4[(1,)](
                *common, fused[0], 0, gate.numel(), inter, width, TIER=tier, PDL=False,
                ActScales=fused[1], ActGlobals=fused[2], tokens=tokens, FORCE_MMA=True,
                WARPS=4 if tier == 0 else 1, num_warps=4 if tier == 0 else 1,
            )
        for actual, expected in zip(fused, ref, strict=True):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        if tokens <= 2:
            for tier in (0, 1):
                compact_gate_up_swiglu_fp4[(1,)](
                    *common, fused[0], 0, gate.numel(), inter, width, TIER=tier, PDL=False,
                    ActScales=fused[1], ActGlobals=fused[2], tokens=tokens,
                    WARPS=4 if tier == 0 else 1, num_warps=4 if tier == 0 else 1,
                )
            for actual, expected in zip(fused, ref, strict=True):
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        checked.append(tokens)
    count[1] = 0
    for output in fused:
        output.zero_()
    compact_gate_up_swiglu_fp4[(1,)](
        *common, fused[0], 0, gate.numel(), inter, width, TIER=1, PDL=False,
        ActScales=fused[1], ActGlobals=fused[2], tokens=tokens, WARPS=1, num_warps=1,
    )
    assert all(torch.count_nonzero(output).item() == 0 for output in fused)
    return {"token_widths": checked, "tiers": ["resident", "cold"], "gemv_token_widths": [1, 2]}



@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-artifact", type=Path, required=True)
    parser.add_argument("--dspark-assets", type=Path, required=True, help="Path to dspark_head.safetensors")
    parser.add_argument("--draft-vocab", type=Path, default=DEFAULT_VOCAB)
    parser.add_argument("--hidden-cases", type=Path, help="Optional FP32 tensor of real draft hidden states [cases,15,H]")
    parser.add_argument("--markov-rank", type=int, default=256)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--rounds", type=int, default=32)
    args = parser.parse_args()
    if args.rounds < 2:
        parser.error("--rounds must be at least two.")
    device = torch.device(args.device)
    if torch.cuda.get_device_capability(device) != (12, 0):
        parser.error("The verification requires an SM120 device.")
    torch.cuda.set_device(device)
    torch.manual_seed(2026)
    weights = load_head_weights(args.target_artifact, device)
    if weights[0].shape[0] != 248168:
        parser.error("The artifact must expose the full MiniCPM-o 5.5 target vocabulary.")
    shape = (8, 15, weights[0].shape[1])
    if args.hidden_cases is None:
        hidden = torch.randn(shape, device=device)
    else:
        hidden = torch.load(args.hidden_cases, weights_only=True, map_location=device).float().contiguous()
        if hidden.ndim != 3 or hidden.shape[0] < 1 or hidden.shape[1:] != shape[1:]:
            parser.error("--hidden-cases must contain at least one [15,H] example.")
    report = {
        "target": "nvidia-sm120",
        "gpu": torch.cuda.get_device_name(device),
        "artifact": str(args.target_artifact.resolve()),
        "flagtree_revision": subprocess.check_output(
            ["git", "-C", str(Path(triton.__file__).resolve().parent), "rev-parse", "HEAD"], text=True,
        ).strip(),
        "torch": torch.__version__,
        "hidden_cases": str(args.hidden_cases) if args.hidden_cases else "seeded_random",
        "verify_head": verify_head_argmax(weights, hidden),
        "workspace": check_restore(device),
        "compact_moe": check_compact_moe(device),
        "dspark_head": check_dspark(args, weights, hidden),
    }
    print(json.dumps(report, indent=2))
    if not report["dspark_head"]["passed_latency"]:
        raise SystemExit("DSparkHead exceeded 0.40 ms/round.")


if __name__ == "__main__":
    main()
