#!/usr/bin/env python3
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Check finite logits and the first greedy token against a llama.cpp reference."""

import argparse
import json
import subprocess
import sys
from pathlib import Path


def read_prompt(path: Path) -> list[int]:
    document = json.loads(path.read_text())
    if not isinstance(document, dict) or set(document) != {"32"}:
        raise ValueError("Prompts must contain exactly one '32' token-ID array.")
    tokens = document["32"]
    if not isinstance(tokens, list) or len(tokens) != 32 or any(
        type(token) is not int or token < 0 for token in tokens
    ):
        raise ValueError("Prompt '32' must contain exactly 32 nonnegative integer token IDs.")
    return tokens


def verify_artifact(artifact: Path) -> dict:
    command = [sys.executable, "-m", "flagmega", "artifact", "verify", str(artifact), "--json"]
    result = subprocess.run(command, capture_output=True, text=True, check=True)
    try:
        payload = json.loads(result.stdout)
    except json.JSONDecodeError:
        payload = {"stdout": result.stdout[-2000:], "stderr": result.stderr[-2000:]}
    if payload.get("ok") is not True:
        raise RuntimeError(f"flagmega artifact verify failed: {json.dumps(payload)}")
    return payload


def is_ragged_abi(runtime) -> bool:
    return len(getattr(runtime, "prepare_arguments", ())) == 14


def new_arguments(torch, device: str, first_token: int, *, ragged: bool = False):
    """Allocate the caller-owned buffers in the artifact's prepare ABI."""
    if ragged:
        return [
            torch.tensor([first_token], dtype=torch.int32, device=device),
            torch.zeros((1,), dtype=torch.int32, device=device),
            torch.zeros((1,), dtype=torch.int32, device=device),
            torch.zeros((48, 1, 1280, 3, 8), dtype=torch.bfloat16, device=device),
            torch.zeros((48, 1, 48, 128, 32, 4), dtype=torch.float32, device=device),
            torch.zeros((1,), dtype=torch.int32, device=device),
            torch.tensor([0, 1], dtype=torch.int32, device=device),
            torch.zeros((16, 16, 2, 256, 4, 32, 8), dtype=torch.bfloat16, device=device),
            torch.tensor([0, 1], dtype=torch.int32, device=device),
            torch.zeros((1,), dtype=torch.int32, device=device),
            torch.zeros((1,), dtype=torch.int64, device=device),
            torch.arange(16, dtype=torch.int32, device=device).reshape(1, 16),
            torch.empty((1, 248320), dtype=torch.float32, device=device),
            torch.empty((1,), dtype=torch.int32, device=device),
        ]
    return [
        torch.tensor([first_token], dtype=torch.int32, device=device),
        torch.zeros((48, 1280, 3, 8), dtype=torch.bfloat16, device=device),
        torch.zeros((48, 48, 128, 32, 4), dtype=torch.float32, device=device),
        torch.zeros((16, 16, 2, 256, 4, 32, 8), dtype=torch.bfloat16, device=device),
        torch.tensor([0, 1], dtype=torch.int32, device=device),
        torch.zeros((1,), dtype=torch.int32, device=device),
        torch.zeros((1,), dtype=torch.int64, device=device),
        torch.arange(16, dtype=torch.int32, device=device).reshape(1, 16),
        torch.empty((1, 248320), dtype=torch.float32, device=device),
        torch.empty((1,), dtype=torch.int32, device=device),
    ]


def reset_state(args):
    """Clear recurrent and paged state while preserving graph-bound addresses."""
    slots = (1, 3, 4, 7, 9, 10) if len(args) == 14 else (1, 2, 3, 5, 6)
    for slot in slots:
        args[slot].zero_()


def advance_ragged(args, torch):
    """Advance position, slot mapping, and sequence length for unified ragged decode."""
    if len(args) == 14:
        args[1].copy_(args[9])
        args[10].copy_(args[9].to(torch.int64))
        args[9].add_(1)


def capture_decode_graph(runtime, torch, device, args):
    reset_state(args)
    # Capture uses a separate prepare binding from the eager launch.
    runtime.prepare(*args)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.device(device), torch.cuda.graph(graph):
        advance_ragged(args, torch)
        runtime.run_into(*args)
    return graph


def check_prompt(launch, torch, prompt, args, expected):
    finite = True
    logits_idx, token_idx = (12, 13) if len(args) == 14 else (8, 9)
    for token in prompt:
        args[0].fill_(token)
        launch()
        finite &= bool(torch.isfinite(args[logits_idx]).all().item())
    actual = int(args[token_idx].item())
    return {
        "logits_finite": finite,
        "first_token": {"expected": expected, "actual": actual, "match": actual == expected},
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    check = modes.add_parser("check")
    check.add_argument("artifact", type=Path)
    check.add_argument("--prompts", type=Path, required=True)
    check.add_argument("--reference", type=Path, required=True)
    check.add_argument("--device", default="cuda:0")
    check.add_argument("--check-graph", action=argparse.BooleanOptionalAction,
                       help="also check CUDA graph replay (enabled by default on CUDA)")
    args = parser.parse_args()

    try:
        verification = verify_artifact(args.artifact)
        prompt = read_prompt(args.prompts)
        reference_document = json.loads(args.reference.read_text())
        reference = reference_document.get("32", {})
        expected = reference.get("first_token") if isinstance(reference, dict) else None
        if type(expected) is not int or expected < 0:
            raise ValueError("Reference '32.first_token' must be a nonnegative integer token ID.")

        import torch
        from flagmega.runtime import load

        device = torch.device(args.device)
        check_graph = args.check_graph if args.check_graph is not None else device.type == "cuda"
        if check_graph and device.type != "cuda":
            raise ValueError("--check-graph requires a CUDA device.")

        runtime = load(args.artifact, device=args.device)
        try:
            buffers = new_arguments(torch, args.device, prompt[0], ragged=is_ragged_abi(runtime))
            runtime.prepare(*buffers)
            eager = check_prompt(
                lambda: (advance_ragged(buffers, torch), runtime.run_into(*buffers)),
                torch, prompt, buffers, expected,
            )
            checks = {"eager": eager}
            if check_graph:
                graph = capture_decode_graph(runtime, torch, device, buffers)
                reset_state(buffers)
                checks["cuda_graph"] = check_prompt(graph.replay, torch, prompt, buffers, expected)
        finally:
            runtime.close()
        finite = all(result["logits_finite"] for result in checks.values())
        passed = finite and all(result["first_token"]["match"] for result in checks.values())
        payload = {
            "numerics": "pass" if passed else "fail",
            "artifact_verified": True,
            "logits_finite": finite,
            "first_token": eager["first_token"],
            "checks": checks,
            "reference_commit": reference_document.get("llama_cpp_revision"),
            "verification": {"ok": verification["ok"], "stage": verification["module"].get("stage")},
        }
        print(json.dumps(payload, indent=2))
        return 0 if passed else 1
    except subprocess.CalledProcessError as error:
        print(json.dumps({"numerics": "fail", "artifact_verified": False, "error": str(error),
                          "stdout": error.stdout, "stderr": error.stderr}, indent=2))
        return error.returncode
    except Exception as error:
        print(json.dumps({"numerics": "fail", "error": str(error)}, indent=2))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
