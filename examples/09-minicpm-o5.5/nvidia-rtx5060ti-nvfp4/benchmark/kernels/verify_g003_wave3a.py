#!/usr/bin/env python3
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Gate the Wave 3A heads on an RTX 5060 Ti using recorded DSpark hidden states."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import torch
import triton

from flagmega.runtime import load
from flagmega.runtime.backends.triton.precompiled import launch_helper_kernel
from flagmega.runtime.host_staged import verify_head
from flagmega.serving.speculative.dflash2_speculative import DFlash2SpeculativeSession
from flagmega.serving.speculative.dspark_head import DSparkHead

ROOT = Path(__file__).resolve().parents[5]
VOCABS = Path("/mnt/home-nas/resource/ml/flagmega-minicpm-o55-local")


def verify_artifact(artifact):
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(filter(None, (str(ROOT / "src"), os.getenv("PYTHONPATH")))))
    subprocess.run(
        [sys.executable, "-m", "flagmega", "artifact", "verify", str(artifact), "--json"],
        cwd=ROOT, check=True, stdout=sys.stderr, env=env,
    )

def load_weights(artifact, device):
    verify_artifact(artifact)
    runtime = load(artifact, device=str(device), trust_verified=True)
    try:
        saved = tuple(field.cpu() for field in runtime.verify_head_weights())
    finally:
        runtime.close()
    return tuple(field.to(device) for field in saved)


def capture_cases(args, device):
    prompts = json.loads(args.capture_prompts.read_text())
    if not prompts or any(not isinstance(ids, list) or not ids for ids in prompts.values()):
        raise ValueError("Capture prompts must map workload names to nonempty token ID lists.")
    for role in ("commit", "commit_step", "draft"):
        verify_artifact(args.drafter_artifact / role)
    verify_artifact(args.target_artifact)
    runtime = load(args.target_artifact, device=str(device), trust_verified=True)
    try:
        state = runtime.create_state()
        with patch.dict(os.environ, FLAGMEGA_DSPARK_DRAFT_VOCAB_SIZE="0"):
            session = DFlash2SpeculativeSession.load(
                runtime, args.drafter_artifact, max_context=max(4096, max(map(len, prompts.values())) + 16),
            )
        head = session.drafter._dspark_head
        select = head.select
        states = []
        anchors = []

        def capture(anchor, hidden):
            states.append(hidden.cpu().clone())
            anchors.append(anchor)
            return select(anchor, hidden)

        with patch.object(head, "select", capture):
            for prompt in prompts.values():
                session.reset(state)
                session.generate(prompt, state, gen_len=16)
        torch.save({"anchors": torch.tensor(anchors), "hidden": torch.stack(states)}, args.hidden_cases)
    finally:
        runtime.close()


def load_cases(path, device, width, vocab):
    fixture = torch.load(path, weights_only=True, map_location="cpu")
    anchors = fixture["anchors"]
    hidden = fixture["hidden"]
    if (hidden.ndim != 3 or hidden.shape[2] != width or not 1 <= hidden.shape[1] <= 16
            or not hidden.is_floating_point() or not torch.isfinite(hidden).all()
            or anchors.shape != (len(hidden),) or anchors.dtype not in (torch.int32, torch.int64)
            or torch.any((anchors < 0) | (anchors >= vocab))):
        raise ValueError("Expected real hidden states [cases, rows, H] with one original anchor ID per case.")
    target = fixture.get("verify_hidden", hidden.flatten(0, 1))
    if (target.ndim != 2 or target.shape[0] < 20 or target.shape[1] != width
            or not target.is_floating_point() or not torch.isfinite(target).all()):
        raise ValueError("Expected at least 20 finite hidden rows for single-token verification.")
    return anchors.tolist(), hidden.to(device, torch.float32).contiguous(), target[:20].to(device, torch.float32)


def check_dspark(args, weights, anchors, hidden):
    vocab, width = weights[0].shape
    options = dict(
        hidden_size=width, vocab_size=vocab, markov_rank=args.markov_rank, enable_confidence_head=True,
        device=hidden.device, packed_weights=weights, draft_rows=hidden.shape[1],
    )
    with patch.dict(os.environ, FLAGMEGA_DSPARK_DRAFT_VOCAB_SIZE="0"):
        full = DSparkHead.load(args.dspark_assets, **options)
    inputs = list(zip(anchors, hidden, strict=True))
    references = [full.select(anchor, rows)[0] for anchor, rows in inputs]
    del full
    report = {}
    for size, path, threshold in ((98304, args.vocab_96k, 0.55), (65536, args.vocab_64k, 0.38)):
        with patch.dict(os.environ, FLAGMEGA_DSPARK_DRAFT_VOCAB_SIZE=str(size),
                        FLAGMEGA_DSPARK_DRAFT_VOCAB_PATH=str(path), FLAGMEGA_DSPARK_EARLY_EXIT_CONF="0.025"):
            head = DSparkHead.load(args.dspark_assets, **options)
        assert head.draft_vocab_size == size
        allowed = set(head.draft_vocab_ids.tolist())
        # Score every row on the same autoregressive inputs so the agreement
        # denominator includes rows the production confidence gate can skip.
        production_threshold = head.conf_threshold
        head.conf_threshold = 0.0
        matched = 0
        for (anchor, rows), expected in zip(inputs, references, strict=True):
            tokens, _ = head.select(anchor, rows)
            assert all(token in allowed for token in tokens)
            matched += sum(actual == ref for actual, ref in zip(tokens, expected, strict=True))
        total = len(inputs) * hidden.shape[1]
        agreement = matched / total
        head.conf_threshold = production_threshold
        head._graph = None
        for anchor, rows in inputs[:4]:
            head.select(anchor, rows)
        if head._graph is None:
            raise RuntimeError("DSparkHead CUDA Graph capture is required for this latency gate.")
        times = []
        for _ in range(2):
            torch.cuda.synchronize(hidden.device)
            start = perf_counter()
            for index in range(args.rounds):
                head.select(*inputs[index % len(inputs)])
            torch.cuda.synchronize(hidden.device)
            times.append(1000 * (perf_counter() - start) / args.rounds)
        report[str(size)] = {
            "vocab": str(path.resolve()), "matches": matched, "rows": total, "top1_agreement": agreement,
            "select_ms_per_round": times, "latency_limit_ms": threshold,
            "passed": agreement >= 0.98 and max(times) <= threshold,
        }
        del head
    return report


def check_screen3(weights, hidden, rounds):
    codes, scales = weights
    vocab, width = codes.shape
    device = codes.device
    argmax, logits = verify_head.bind_sm120_dp4a3_verify_head(*weights, max_tokens=1)
    out = torch.empty(1, dtype=torch.int32, device=device)
    matched = 0
    for row in hidden.split(1):
        expected = logits(row).argmax().item()
        argmax(row, None, out)
        matched += out.item() == expected

    # Measure only the persistent screen kernel with prepared production inputs.
    planes = verify_head.head_plane_views(codes)
    scratch = verify_head._alloc_dp4a3_workspace(width, vocab, device)
    launch_helper_kernel(
        "verify_head_dp4a3.prep_x_q8_m8", verify_head._load_dp4a3_kernel("prep_x_q8_m8"), (width // 128,),
        (hidden[:1], scratch.codes, scratch.stats, scratch.screened_count, width, 1, True),
        {"num_warps": 8, "enable_fp_fusion": False}, device=device,
    )
    ctas = verify_head._HEAD_SCREEN_CTAS

    def screen():
        launch_helper_kernel(
            "verify_head_dp4a3.screen3_dp4a_m1",
            verify_head._load_dp4a3_kernel("screen3_dp4a_m1", "sm120_verify_head_screen3"),
            (ctas,), (scratch.codes, scratch.stats, *planes[:2], scales, scratch.screened_upper,
                      scratch.block_best_row, vocab, width, ctas, verify_head._HEAD_SCREEN_QUAD_TILE_N),
            {"num_warps": verify_head._HEAD_SCREEN_WARPS}, device=device,
        )

    screen()
    torch.cuda.synchronize(device)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, capture_error_mode="thread_local"):
        screen()
    times = []
    for _ in range(2):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(rounds):
            graph.replay()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end) / rounds)
    return {
        "argmax_matches": matched, "argmax_cases": len(hidden), "screen_ms": times,
        "passed": matched == len(hidden) == 20 and max(times) <= 0.48,
    }


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-artifact", required=True, type=Path)
    parser.add_argument("--dspark-assets", required=True, type=Path)
    parser.add_argument("--hidden-cases", required=True, type=Path,
                        help="Torch dict with real drafter 'hidden' [cases, rows, H], 'anchors' [cases], "
                             "and optional real target 'verify_hidden' [20 or more, H].")
    parser.add_argument("--capture-prompts", type=Path,
                        help="Capture and save --hidden-cases using a JSON mapping workloads to prompt token IDs.")
    parser.add_argument("--drafter-artifact", type=Path, help="Compiled DSpark artifact directory for capture.")
    parser.add_argument("--vocab-96k", type=Path, default=VOCABS / "draft_vocab_96k.pt")
    parser.add_argument("--vocab-64k", type=Path, default=VOCABS / "draft_vocab_64k_v2.pt")
    parser.add_argument("--markov-rank", type=int, default=256)
    parser.add_argument("--rounds", type=int, default=32)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.rounds < 2:
        parser.error("--rounds must be at least two.")
    if args.capture_prompts is not None and args.drafter_artifact is None:
        parser.error("--capture-prompts requires --drafter-artifact.")
    device = torch.device(args.device)
    if torch.cuda.get_device_capability(device) != (12, 0) or "RTX 5060 Ti" not in torch.cuda.get_device_name(device):
        parser.error("The latency gates require an RTX 5060 Ti (SM120).")
    torch.cuda.set_device(device)
    if args.capture_prompts is not None:
        capture_cases(args, device)
    weights = load_weights(args.target_artifact, device)
    vocab, width = weights[0].shape
    if (vocab, width) != (248168, 2048):
        parser.error("The target artifact must expose the MiniCPM-o 5.5 vocabulary and hidden width.")
    anchors, draft_hidden, verify_hidden = load_cases(args.hidden_cases, device, width, vocab)
    dspark = check_dspark(args, weights, anchors, draft_hidden)
    screen3 = check_screen3(weights, verify_hidden, args.rounds)
    revision = subprocess.check_output(
        ["git", "-C", str(Path(triton.__file__).resolve().parent), "rev-parse", "HEAD"], text=True,
    ).strip()
    print(json.dumps({
        "target": "nvidia-sm120", "gpu": torch.cuda.get_device_name(device), "torch": torch.__version__,
        "flagtree_revision": revision, "artifact": str(args.target_artifact.resolve()),
        "hidden_cases": str(args.hidden_cases.resolve()), "dspark_head": dspark, "verify_head_screen3": screen3,
    }, indent=2))
    if not screen3["passed"] or not all(result["passed"] for result in dspark.values()):
        raise SystemExit("Wave 3A GPU verification failed.")


if __name__ == "__main__":
    main()
