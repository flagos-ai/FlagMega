#!/usr/bin/env python3
"""Capture llama.cpp reference IDs or compare the first generated ID per prompt."""

import argparse
import json
from pathlib import Path
from urllib.request import Request, urlopen

from benchmark import generate, read_prompts


def reference_ids(server, prompts):
    references = {}
    for length, prompt in prompts.items():
        payload = {"prompt": prompt, "temperature": 0, "n_predict": 1, "return_tokens": True, "cache_prompt": False}
        request = Request(server.rstrip("/") + "/completion", json.dumps(payload).encode(),
                          headers={"Content-Type": "application/json"})
        with urlopen(request, timeout=180) as response:
            result = json.load(response)
        tokens = result["tokens"]
        if len(tokens) != 1 or type(tokens[0]) is not int or tokens[0] < 0:
            raise ValueError(f"llama.cpp must return one generated token ID for prompt length {length}.")
        references[str(length)] = tokens[0]
    return references


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    reference = modes.add_parser("reference")
    reference.add_argument("--server", required=True, help="llama-server URL for the same GGUF and PLE shard")
    reference.add_argument("--prompts", type=Path, required=True)
    reference.add_argument("--output", type=Path, required=True)
    check = modes.add_parser("check")
    check.add_argument("artifact", type=Path)
    check.add_argument("--prompts", type=Path, required=True)
    check.add_argument("--reference", type=Path, required=True)
    check.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    prompts = read_prompts(args.prompts)
    if args.mode == "reference":
        args.output.write_text(json.dumps(reference_ids(args.server, prompts), indent=2) + "\n")
        return 0

    references = json.loads(args.reference.read_text())
    if (not isinstance(references, dict) or set(references) != {str(length) for length in prompts}
            or any(type(token) is not int or token < 0 for token in references.values())):
        parser.error("--reference must contain one first-token ID for each prompt length.")

    import torch
    from flagmega.runtime import load

    runtime = load(args.artifact, device=args.device)
    try:
        comparisons = {}
        for length, prompt in prompts.items():
            ids, _ = generate(runtime, torch, prompt, device=args.device, count=1)
            expected = references[str(length)]
            comparisons[length] = {"reference": expected, "actual": ids[0], "match": ids[0] == expected}
    finally:
        runtime.close()
    passed = all(result["match"] for result in comparisons.values())
    print(json.dumps({"numerics": "pass" if passed else "fail", "prompts": comparisons}, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
