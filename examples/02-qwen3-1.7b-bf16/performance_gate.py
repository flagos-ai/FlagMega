# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Gate batch-one Qwen3-1.7B BF16 decode against the PR base on the same GPU."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shlex
import statistics
import subprocess
import sys
import tempfile
import time

MODEL = "Qwen/Qwen3-1.7B"
REVISION = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
CHECKPOINT_FILES = {
    "config.json": "1ddb5b89ebc90dcb417a45c213d818577e65976454d29385c8f6140771d95197",
    "model.safetensors.index.json": "0d660e94b165eb912669a5249dff44b83188c4777a07ddb9611fb78d91b0578d",
    "model-00001-of-00002.safetensors": "169ad53ec313c3a34b06c0809216e4fc072cce444a5d4ff2b59690d064130ed5",
    "model-00002-of-00002.safetensors": "912becff8d60672aa8628ef08c05898d9adf17c2ad4ae3caf99b065622fdeff9",
}
PROFILE = "vllm-493bd8323-inductor-level3"
PROMPT_TOKEN = 9707  # "Hello", as in example 02.
CONTEXT = 128
STEPS = 100
MAX_SLOWDOWN = 0.10


def target_for_device(torch):
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expose exactly one GPU to the FlagMega performance gate.")
    props = torch.cuda.get_device_properties(0)
    if torch.version.hip:
        architecture = props.gcnArchName.split(":", 1)[0]
        if architecture in {"gfx1100", "gfx1201"}:
            return f"amd-{architecture}"
    elif torch.cuda.get_device_capability(0) == (9, 0):
        return "nvidia-sm90"
    raise RuntimeError(f"The Qwen3-1.7B gate has no target for {props.name}.")


def download_modelscope_checkpoint(cache):
    cache.mkdir(parents=True, exist_ok=True)
    for filename, expected_digest in CHECKPOINT_FILES.items():
        destination = cache / filename
        if destination.is_file():
            continue
        print(f"Resolving {MODEL}@{REVISION}/{filename} from ModelScope", flush=True)
        url = f"https://modelscope.cn/models/{MODEL}/resolve/master/{filename}"
        with tempfile.TemporaryDirectory(dir=cache) as work:
            download = Path(work) / filename
            command = [
                "curl", "--fail", "--silent", "--show-error", "--location",
                "--connect-timeout", "10", "--speed-limit", "1024", "--speed-time", "60",
                "--continue-at", "-", "--output", str(download), url,
            ]
            for attempt in range(3):
                result = subprocess.run(command, check=False)
                if result.returncode == 0:
                    break
                if attempt == 2:
                    result.check_returncode()
                time.sleep(2 ** attempt)
            digest = hashlib.sha256()
            with download.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(chunk)
            if digest.hexdigest() != expected_digest:
                raise ValueError(f"ModelScope checkpoint file {filename} differs from {MODEL}@{REVISION}.")
            download.replace(destination)


def resolve_checkpoint(local_path):
    if local_path is None:
        from huggingface_hub import constants, hf_hub_download

        source = f"{MODEL}@{REVISION}"
        mirror_cache = Path(constants.HF_HOME) / "flagmega" / "Qwen3-1.7B" / REVISION
        if all((mirror_cache / filename).is_file() for filename in CHECKPOINT_FILES):
            return mirror_cache, source
        try:
            for filename in CHECKPOINT_FILES:
                print(f"Resolving {source}/{filename}", flush=True)
                path = Path(hf_hub_download(MODEL, filename, revision=REVISION)).parent
        except Exception as error:
            if constants.HF_HUB_OFFLINE:
                raise
            print(f"Hugging Face download failed ({type(error).__name__}), trying ModelScope.", flush=True)
            download_modelscope_checkpoint(mirror_cache)
            return mirror_cache, source
        return path, source

    path = local_path.resolve()
    missing = [filename for filename in CHECKPOINT_FILES if not (path / filename).is_file()]
    if missing:
        raise ValueError(f"Incomplete Qwen3-1.7B checkpoint at {path}: {', '.join(missing)}.")
    return path, str(path)


def run_cli(python, log, *args):
    command = [str(python), "-m", "flagmega", *map(str, args), "--json"]
    print(shlex.join(command), flush=True)
    with log.open("w") as output:
        result = subprocess.run(command, stdout=output, check=False)
    if result.returncode:
        print(log.read_text(), file=sys.stderr, end="")
        raise SystemExit(result.returncode)


def build_artifact(python, work, checkpoint, target):
    work.mkdir()
    artifact = work / "artifact"
    run_cli(python, work / "compile.json", "compile", "--model", checkpoint, "--full-model", "--mode", "decode-1",
            "--numerical-profile", PROFILE, "--target", target, "--emit-executable", "--output", artifact)
    run_cli(python, work / "verify.json", "artifact", "verify", artifact)
    return artifact


def decode(artifact, mode):
    import torch
    from flagmega.runtime import load

    with torch.inference_mode():
        runtime = load(artifact, device="cuda:0")
        try:
            state = runtime.create_state()
            input_ids = torch.tensor([PROMPT_TOKEN], dtype=torch.int32, device="cuda:0")
            logits, next_token = runtime.create_outputs()
            runtime.prepare(input_ids, state, logits=logits, next_token=next_token)

            def step():
                runtime.run_into(logits, next_token, input_ids, state)
                input_ids.copy_(next_token.reshape_as(input_ids))

            if mode == "check":
                tokens = torch.empty(CONTEXT + STEPS, dtype=torch.int32, device="cuda:0")
                finite = torch.empty_like(tokens, dtype=torch.bool)
                for index in range(CONTEXT + STEPS):
                    step()
                    tokens[index].copy_(input_ids[0])
                    finite[index].copy_(torch.isfinite(logits).all())
                if not finite.all().item():
                    raise RuntimeError(f"Non-finite logits in {artifact}.")
                return tokens.tolist()

            # Fill the KV cache and warm up before starting the timer.
            for _ in range(CONTEXT):
                step()
            torch.cuda.synchronize()
            start = time.perf_counter()
            for _ in range(STEPS):
                step()
            torch.cuda.synchronize()
            return (time.perf_counter() - start) * 1000 / STEPS
        finally:
            runtime.close()


def run_sample(python, artifact, mode):
    command = [str(python), str(Path(__file__).resolve()), "--artifact", str(artifact), "--mode", mode]
    result = subprocess.run(command, stdout=subprocess.PIPE, text=True, check=False)
    if result.returncode:
        print(result.stdout, file=sys.stderr)
        raise SystemExit(result.returncode)
    return json.loads(result.stdout.splitlines()[-1])


def compare_latency(baseline, candidate):
    if len(baseline) != 2 or len(candidate) != 2:
        raise ValueError("The gate requires two samples per revision.")
    if any(not math.isfinite(value) or value <= 0 for value in (*baseline, *candidate)):
        raise ValueError("All latency samples must be finite and positive.")
    baseline_median = statistics.median(baseline)
    candidate_median = statistics.median(candidate)
    return candidate_median / baseline_median - 1, candidate_median > baseline_median * (1 + MAX_SLOWDOWN)


def run_gate(args, work):
    import torch

    target = target_for_device(torch)
    checkpoint, checkpoint_source = resolve_checkpoint(args.checkpoint)
    interpreters = {"baseline": args.baseline_python, "candidate": Path(sys.executable)}
    artifacts = {side: build_artifact(python, work / side, checkpoint, target) for side, python in interpreters.items()}
    tokens = {side: run_sample(python, artifacts[side], "check") for side, python in interpreters.items()}
    if tokens["baseline"] != tokens["candidate"]:
        raise RuntimeError("Greedy decode differs from the PR base. Timing was not run.")
    print(f"Numerical gate passed for {len(tokens['baseline'])} tokens.", flush=True)

    samples = {side: [] for side in interpreters}
    for side in ("baseline", "candidate", "candidate", "baseline"):
        latency = run_sample(interpreters[side], artifacts[side], "measure")
        samples[side].append(latency)
        print(f"{side} sample {len(samples[side])}: {latency:.6f} ms/token", flush=True)
    slowdown, regressed = compare_latency(samples["baseline"], samples["candidate"])
    gpu_runtime = f"ROCm {torch.version.hip}" if torch.version.hip else f"CUDA {torch.version.cuda}"
    summary = ("### FlagMega Qwen3-1.7B decode performance\n\n"
               f"- GPU: {torch.cuda.get_device_name(0)} (`{target}`), PyTorch {torch.__version__}, {gpu_runtime}\n"
               f"- Checkpoint: `{checkpoint_source}`, BF16, greedy from token `{PROMPT_TOKEN}`\n"
               f"- Boundary: synchronized host time for {STEPS} decode steps after {CONTEXT} context tokens, "
               "including in-device greedy feedback. Excludes loading, JIT, state allocation and warmup.\n"
               f"- Baseline: FlagTree `{args.baseline_revision}`, FlagMega `{args.baseline_flagmega}`, "
               f"{samples['baseline']} ms/token\n"
               f"- Candidate: FlagTree `{args.candidate_revision}`, FlagMega `{args.candidate_flagmega}`, "
               f"{samples['candidate']} ms/token\n"
               f"- Median change: {slowdown:+.2%}. Maximum permitted slowdown: {MAX_SLOWDOWN:.0%}.\n")
    print(summary, flush=True)
    if summary_path := os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(summary_path, "a", encoding="utf-8") as output:
            output.write(summary)
    if regressed:
        raise SystemExit("FlagMega example decode performance regressed.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path)
    parser.add_argument("--mode", choices=("check", "measure"))
    parser.add_argument("--baseline-python", type=Path)
    parser.add_argument("--checkpoint", type=Path, help="Local copy of the pinned Qwen3-1.7B checkpoint")
    for field in ("baseline-revision", "candidate-revision", "baseline-flagmega", "candidate-flagmega"):
        parser.add_argument(f"--{field}")
    args = parser.parse_args()
    if args.artifact and args.mode and not args.checkpoint and not args.baseline_python:
        print(json.dumps(decode(args.artifact, args.mode)), flush=True)
    elif not args.artifact and not args.mode and all(
        (args.baseline_python, args.baseline_revision, args.candidate_revision, args.baseline_flagmega,
         args.candidate_flagmega)):
        with tempfile.TemporaryDirectory(prefix="flagmega-example-") as work:
            run_gate(args, Path(work))
    else:
        parser.error("Specify --artifact and --mode, or the baseline interpreter and both revision pairs.")


if __name__ == "__main__":
    main()
