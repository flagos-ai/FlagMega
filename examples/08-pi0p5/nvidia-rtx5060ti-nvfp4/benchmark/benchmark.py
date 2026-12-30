# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Measure synchronized host-to-host Pi0.5 graph inference after the FP32 gate."""

import argparse
import json
import shlex
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import triton

from benchmark_sota import git_head, gpu_snapshot
from generate_reference import REFERENCE_DIR, SEED, load_observations

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pi0p5"))
from build_suite import set_cache, sha256, write_json  # noqa: E402
from runtime_pipeline import STAGES, Pi0p5Pipeline  # noqa: E402

HERE = Path(__file__).resolve().parent
WARMUP = 30
ITERATIONS = 200
STAGE_ITERATIONS = 30
BOUNDARY = ("CPU uint8 LIBERO observation and per-call noise -> pinned H2D and image patching -> "
            "vision/language prefix -> ten expert steps -> action unnormalization and FP32 D2H")
REPO = HERE.parents[3]


def worker(args):
    suite = json.loads((args.suite / "suite.json").read_text())
    numerics = read_gate(args.numerics)
    if (suite["artifacts"] != numerics["artifacts"]
            or sha256(args.observations) != numerics["observations_sha256"]):
        raise ValueError("Suite and observations must match the numerics gate")
    for artifact in suite["artifacts"].values():
        if sha256(Path(artifact["path"]) / "artifact.json") != artifact["sha256"]:
            raise ValueError(f"Manifest changed after the numerics gate: {artifact['path']}")
    set_cache(suite["cache"])
    frames = load_observations(args.observations)
    started_gpu = gpu_snapshot()
    torch.manual_seed(SEED)
    output = []
    elapsed = []
    with Pi0p5Pipeline(suite, verified=True, overlap=False if args.serial else None) as pipeline:
        for i in range(WARMUP):
            pipeline.infer(frames[i % len(frames)])
        torch.cuda.synchronize()
        torch.manual_seed(SEED + 1)
        for i in range(ITERATIONS):
            observation = frames[i % len(frames)]
            torch.cuda.synchronize()
            start = time.perf_counter_ns()
            actions = pipeline.infer(observation)["actions"]
            torch.cuda.synchronize()
            elapsed.append((time.perf_counter_ns() - start) / 1e6)
            output.append(actions)
        if not np.isfinite(output).all() or not np.isfinite(elapsed).all() or min(elapsed) <= 0:
            raise ValueError("Invalid timed outputs or latency samples")
        finished_gpu = gpu_snapshot()
        breakdown = {name: [] for name in STAGES}
        pipeline.enable_stage_profiling()
        for i in range(WARMUP):
            pipeline.infer(frames[i % len(frames)])
        for i in range(STAGE_ITERATIONS):
            pipeline.infer(frames[i % len(frames)])
            for name, duration in pipeline.stage_ms().items():
                breakdown[name].append(duration)
    if any(not np.isfinite(samples).all() or min(samples) <= 0 for samples in breakdown.values()):
        raise ValueError("Invalid CUDA event timing samples")
    report = {
        "overlap": pipeline.overlap,
        "p50_ms": float(np.percentile(elapsed, 50)),
        "p95_ms": float(np.percentile(elapsed, 95)),
        "mean_ms": float(np.mean(elapsed)),
        "samples_ms": elapsed,
        "stages_p50_ms": {stage: float(np.median(samples)) for stage, samples in breakdown.items()},
        "stage_samples_ms": breakdown,
        "gpu_before_timing": started_gpu,
        "gpu_after_timing": finished_gpu,
        "torch": str(torch.__version__),
        "triton": triton.__version__,
        "cuda": torch.version.cuda,
    }
    write_json(args.output, report)
    print(f"{report['p50_ms']:.6f} ms p50, {report['stages_p50_ms']}", flush=True)


def run(command):
    print(f"$ {shlex.join(command)}", flush=True)
    child = subprocess.run(command)
    if child.returncode:
        raise SystemExit(child.returncode)


def read_gate(path):
    report = json.loads(path.read_text())
    if report["numerics"] != "pass" or report["mode"] != "cuda_graph" or not all(report["checks"].values()):
        raise ValueError("The current graph numerics gate must pass before timing")
    return report


def benchmark(args):
    gate = [
        sys.executable, str(HERE / "numerics.py"), "--suite", str(args.suite),
        "--observations", str(args.observations), "--reference", str(args.reference),
        "--output", str(args.numerics),
    ]
    run(gate)
    numerics = read_gate(args.numerics)
    timing_runs = []
    commands = []
    for i in range(args.runs):
        output = args.output.with_name(f"{args.output.stem}-run-{i + 1}.json")
        command = [
            sys.executable, str(Path(__file__).resolve()), "--worker", "--suite", str(args.suite),
            "--observations", str(args.observations), "--numerics", str(args.numerics), "--output", str(output),
        ]
        if args.serial:
            command.append("--serial")
        run(command)
        commands.append(command)
        timing_runs.append(json.loads(output.read_text()))
    if json.loads((args.suite / "suite.json").read_text())["artifacts"] != numerics["artifacts"]:
        raise ValueError("Suite changed during timing")
    latencies = [run["p50_ms"] for run in timing_runs]
    report = {
        "overlap": timing_runs[0]["overlap"],
        "runs": [1000.0 / latency for latency in latencies],
        "runs_ms": latencies,
        "unit": "Hz",
        "numerics": "pass",
        "numerics_sha256": sha256(args.numerics),
        "boundary": BOUNDARY,
        "seed": SEED,
        "warmup": WARMUP,
        "iterations": ITERATIONS,
        "frames": numerics["frames"],
        "observations_sha256": numerics["observations_sha256"],
        "artifacts": numerics["artifacts"],
        "flagmega": git_head(REPO),
        "flagtree": git_head(REPO.parent / "flagtree"),
        "flagtree_worktree_dirty": bool(subprocess.check_output(
            ["git", "-C", str(REPO.parent / "flagtree"), "status", "--porcelain", "--untracked-files=normal"]
        )),
        "libtriton": str(Path(triton._C.libtriton.__file__).resolve()),
        "libtriton_sha256": sha256(triton._C.libtriton.__file__),
        "target": "nvidia-sm120",
        "codegen_backend": "triton",
        "commands": commands,
        "timing_runs": timing_runs,
    }
    write_json(args.output, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", type=Path, required=True)
    parser.add_argument("--numerics", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--observations", type=Path, default=REFERENCE_DIR / "pi05_libero.npz")
    parser.add_argument("--reference", type=Path, default=REFERENCE_DIR / "reference_fp32.npz")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--serial", action="store_true", help="Time the serial CUDA graph.")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be positive")
    if args.worker:
        worker(args)
    else:
        benchmark(args)


if __name__ == "__main__":
    main()
