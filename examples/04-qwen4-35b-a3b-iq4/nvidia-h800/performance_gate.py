# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Gate the tuned Qwen4 IQ4_XS example against its measured H800 baseline."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
import tempfile

from benchmark import OUTPUT_TOKENS, read_prompts
from numerics import compare_perplexity, evaluate_perplexity

HERE = Path(__file__).resolve().parent
PROMPT_LENGTH = 128
SAMPLES = 3
MAX_SLOWDOWN = 0.10
MAX_PPL_INCREASE = 0.01
TARGET = "nvidia-sm90"
CHECKPOINT_SHARD = "Qwen4-35B-A3B-IQ4_XS-00001-of-00003.gguf"
WORKLOAD = {
    "prompt_tokens": PROMPT_LENGTH,
    "output_tokens": OUTPUT_TOKENS,
    "batch_size": 1,
    "sampling": "greedy",
    "measurement_boundary": "host-visible first to last generated token",
}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_checkpoint(checkpoint, hashes):
    if checkpoint.name != CHECKPOINT_SHARD:
        raise ValueError("Pass shard 1 of the Qwen4 IQ4_XS checkpoint.")
    for filename, expected in hashes.items():
        path = checkpoint.with_name(filename)
        if not path.is_file() or sha256(path) != expected:
            raise ValueError(f"Checkpoint file {path} does not match the performance baseline.")


def verify_device(torch, baseline):
    if torch.version.hip or torch.cuda.device_count() != 1 or torch.cuda.get_device_capability(0) != (9, 0):
        raise ValueError("Expose one NVIDIA H800 (SM90) to the Qwen4 gate.")
    props = torch.cuda.get_device_properties(0)
    if (props.name not in {"NVIDIA H800", "NVIDIA H800 80GB HBM3"}
            or props.multi_processor_count != 132 or props.total_memory < 75 * 1024**3):
        raise ValueError(f"The Qwen4 gate requires an H800 SXM 80GB, got {props.name}.")
    driver, sm, memory = subprocess.check_output([
        "nvidia-smi", "-i", f"GPU-{props.uuid}",
        "--query-gpu=driver_version,clocks.applications.graphics,clocks.applications.memory",
        "--format=csv,noheader,nounits",
    ], text=True).strip().split(", ")
    if [sm, memory] != [str(clock) for clock in baseline["application_clocks_mhz"]]:
        raise ValueError(f"H800 application clocks must match the recorded SM and memory clocks, got {sm}/{memory} MHz.")
    return driver


def compare_latency(reference, candidate):
    for samples in (reference, candidate):
        if len(samples) != SAMPLES or any(
            type(value) not in (int, float) or not math.isfinite(value) or value <= 0 for value in samples
        ):
            raise ValueError(f"Expected {SAMPLES} finite positive latency samples per revision.")
    return median(candidate) > median(reference) * (1 + MAX_SLOWDOWN)


def run_gate(args, work):
    import torch

    baseline = json.loads((HERE / "performance_baseline.json").read_text())
    if baseline["workload"] != WORKLOAD:
        raise ValueError("Qwen4 workload differs from the performance baseline.")
    driver = verify_device(torch, baseline)
    prompts_path = HERE / "prompts.json"
    if sha256(prompts_path) != baseline["prompts_sha256"]:
        raise ValueError("Qwen4 prompts differ from the performance baseline.")
    verify_checkpoint(args.checkpoint, baseline["checkpoint_sha256"])

    artifact = work / "artifact"
    subprocess.run([
        sys.executable, str(HERE / "compile.py"),
        "--checkpoint", str(args.checkpoint), "--output", str(artifact),
    ], check=True)
    manifest = json.loads((artifact / "artifact.json").read_text())
    if manifest["target"] != TARGET:
        raise ValueError(f"The Qwen4 gate requires a {TARGET} artifact.")

    numerics = evaluate_perplexity(artifact, read_prompts(prompts_path), "cuda:0")
    result = compare_perplexity(numerics, baseline["perplexity_reference"], MAX_PPL_INCREASE)
    print(json.dumps(result, allow_nan=False), flush=True)
    if not result["pass"]:
        raise SystemExit("Qwen4 example numerics failed.")

    torch.cuda.empty_cache()
    benchmark_output = work / "benchmark.json"
    subprocess.run([
        sys.executable, str(HERE / "benchmark.py"), str(artifact),
        "--prompts", str(prompts_path), "--runs", str(SAMPLES), "--output", str(benchmark_output),
    ], check=True)
    verify_device(torch, baseline)
    measured = json.loads(benchmark_output.read_text())
    if any(measured[key] != value for key, value in WORKLOAD.items() if key != "prompt_tokens"):
        raise ValueError("Qwen4 benchmark reported a different measurement boundary.")
    samples = [run["decode_interval_ms"] for run in measured["prompts"][str(PROMPT_LENGTH)]["runs"]]
    reference = baseline["samples_ms_per_token"]
    regressed = compare_latency(reference, samples)
    summary = (
        "### FlagMega Qwen4-35B-A3B IQ4_XS decode performance\n\n"
        f"- NVIDIA H800 SXM 80GB (`{TARGET}`), driver {driver}, PyTorch {torch.__version__}, CUDA {torch.version.cuda}\n"
        f"- Application clocks {baseline['application_clocks_mhz']} MHz (SM, memory)\n"
        f"- {PROMPT_LENGTH} prompt tokens, batch-one greedy decode, {OUTPUT_TOKENS - 1} host-visible token intervals\n"
        f"- Baseline {baseline['source']}, FlagTree `{baseline['flagtree_revision']}` (overlay `{baseline['flagtree_overlay']}`), "
        f"FlagMega `{baseline['flagmega_revision']}`, artifact `{baseline['artifact_semantic_hash']}`, "
        f"driver {baseline['driver']}, PyTorch {baseline['pytorch']}, CUDA {baseline['cuda']}\n"
        f"- Candidate FlagTree `{args.candidate_revision}`, FlagMega `{args.candidate_flagmega}`, "
        f"artifact `{manifest['semantic_hash']}`\n"
        f"- Baseline {reference} ms/token, median {median(reference):.6f}\n"
        f"- Candidate {samples} ms/token, median {median(samples):.6f}\n"
        f"- Maximum median slowdown {MAX_SLOWDOWN:.0%}\n"
    )
    print(summary, flush=True)
    if summary_path := os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(summary_path, "a", encoding="utf-8") as output:
            output.write(summary)
    if regressed:
        raise SystemExit("Qwen4 example decode performance regressed.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--candidate-revision", required=True)
    parser.add_argument("--candidate-flagmega", required=True)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="flagmega-qwen4-gate-") as directory:
        run_gate(args, Path(directory))


if __name__ == "__main__":
    main()
