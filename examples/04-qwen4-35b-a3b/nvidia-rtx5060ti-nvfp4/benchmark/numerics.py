#!/usr/bin/env python3
"""Require finite FP32 logits and exact greedy tokens at every step."""

import argparse
import json
from pathlib import Path

from benchmark import OUTPUT_TOKENS, PROMPTS, generate, read_prompts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact", type=Path)
    parser.add_argument("--prompts", type=Path, default=PROMPTS)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    import torch
    from flagmega.runtime import load

    runtime = load(args.artifact, device=args.device)
    rows = {}
    try:
        state = runtime.create_state()
        for length, prompt in read_prompts(args.prompts).items():
            step = 0

            def check_token(logits, token):
                nonlocal step
                step += 1
                if logits.dtype != torch.float32 or not torch.isfinite(logits).all().item():
                    raise RuntimeError(f"Prompt length {length}, step {step}: expected finite FP32 logits.")
                if logits.argmax().item() != int(token.item()):
                    raise RuntimeError(f"Prompt length {length}, step {step}: greedy token differs from FP32 argmax.")

            ids, _ = generate(runtime, torch, prompt, device=args.device, count=OUTPUT_TOKENS,
                              check_token=check_token, state=state)
            rows[length] = {"checked_steps": step, "finite_fp32_logits": True, "exact_greedy": True,
                            "generated_token_ids": ids}
    finally:
        runtime.close()
    document = json.dumps({"artifact": str(args.artifact.resolve()), "numerics": "pass", "prompts": rows},
                          indent=2) + "\n"
    if args.output:
        args.output.write_text(document)
    print(document, end="")


if __name__ == "__main__":
    main()
