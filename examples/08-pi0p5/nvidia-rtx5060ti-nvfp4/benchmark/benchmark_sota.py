# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Benchmark the pinned FlashRT Pi0.5 fused NVFP4 pipeline on the leased SM120 GPU."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile

import numpy as np

from generate_reference import (
    CHECKPOINT,
    PROMPT,
    REFERENCE_DIR,
    SEED,
    load_observations,
    robot_actions,
    tokenize,
)

FLASHRT = Path("/home/sunnycase/.cache/flagmega-pi0p5/FlashRT")
FLASHRT_REV = "28cd2c8524c006e0853bb176757f64c797daffb4"
FLAGTREE = Path("/mnt/home-nas/work/repo/flagtree")
GPU = "NVIDIA GeForce RTX 5060 Ti"
WARMUP = 30
ITERATIONS = 200
STAGES = ("copy/transfer", "vision", "language_prefix", "action_expert")


def write_json(path, payload):
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git_head(repo):
    return subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()


def gpu_snapshot():
    fields = ("name", "uuid", "driver_version", "clocks.current.graphics", "clocks.current.memory", "power.limit")
    command = ["nvidia-smi", f"--query-gpu={','.join(fields)}", "--format=csv,noheader,nounits"]
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible:
        if "," in visible:
            raise RuntimeError(f"Expected one leased GPU, got CUDA_VISIBLE_DEVICES={visible}")
        command.extend(("--id", visible))
    values = subprocess.check_output(command, text=True).strip().splitlines()
    if len(values) != 1:
        raise RuntimeError(f"Expected one leased GPU, got {values}")
    snapshot = dict(zip(fields, values[0].split(", "), strict=True))
    if snapshot["name"] != GPU:
        raise RuntimeError(f"Expected {GPU}, got {snapshot['name']}")
    return snapshot


def measure_e2e(args, output_dir, env):
    base = [
        sys.executable,
        str(args.flashrt / "tools" / "bench_pi05_e2e.py"),
        "--checkpoint", str(args.checkpoint),
        "--observations", str(args.observations),
        "--kernel-mode", "fused",
        "--no-state-prompt",
        "--warmup", str(WARMUP),
        "--iterations", str(ITERATIONS),
        "--seed", str(SEED),
    ]
    measurements = []
    commands = []
    fixture_hash = sha256(args.observations)
    for i in range(1, 4):
        output = output_dir / f"run-{i}.json"
        command = [*base, "--output", str(output)]
        commands.append(shlex.join(command))
        print(f"Timing run {i}/3: {commands[-1]}", flush=True)
        logfile = output.with_suffix(".log")
        with logfile.open("w") as log:
            result = subprocess.run(command, cwd=args.flashrt, env=env, stdout=log, stderr=subprocess.STDOUT)
        print(logfile.read_text(), end="", flush=True)
        result.check_returncode()
        report = json.loads(output.read_text())
        expected = {
            "kernel_mode": "fused",
            "gpu": GPU,
            "profile": "nvfp4-full",
            "state_in_prompt": False,
            "finite": True,
            "batch": 1,
            "views": 2,
            "denoise_steps": 10,
            "chunk_size": 10,
            "warmup": WARMUP,
            "iterations": ITERATIONS,
            "seed": SEED,
            "every_ms": 0,
            "stay_awake": False,
            "fixture_sha256": fixture_hash,
        }
        for name, value in expected.items():
            if report[name] != value:
                raise ValueError(f"{output}: expected {name}={value!r}, got {report[name]!r}")
        with np.load(output.with_suffix(".npz"), allow_pickle=False) as samples:
            times = samples["e2e_ms"]
            if times.shape != (ITERATIONS,) or not np.isfinite(times).all() or (times <= 0).any():
                raise ValueError(f"Invalid elapsed times in {output.with_suffix('.npz')}")
            np.testing.assert_equal(report["p50_ms"], np.percentile(times, 50))
            np.testing.assert_equal(report["p95_ms"], np.percentile(times, 95))
            np.testing.assert_equal(report["mean_ms"], times.mean())
            np.testing.assert_equal(report["min_ms"], times.min())
        if measurements and report["kernel_sha256"] != measurements[0]["kernel_sha256"]:
            raise RuntimeError("FlashRT kernel binary changed during timing")
        measurements.append(report)
    return commands, measurements


def action_metrics(actual, reference):
    actual = actual.astype(np.float64).ravel()
    reference = reference.astype(np.float64).ravel()
    error = actual - reference
    reference_norm = np.linalg.norm(reference)
    return {
        "cosine": float((actual @ reference) / (np.linalg.norm(actual) * reference_norm)),
        "relative_l2": float(np.linalg.norm(error) / reference_norm),
        "mae": float(np.abs(error).mean()),
    }


def summarize_accuracy(actual, reference):
    frames = [
        {"frame": i, **action_metrics(got, want)}
        for i, (got, want) in enumerate(zip(actual, reference, strict=True))
    ]
    return {
        "per_frame": frames,
        "aggregate": {
            "pooled": action_metrics(actual, reference),
            "mean": {name: float(np.mean([frame[name] for frame in frames])) for name in ("cosine", "relative_l2", "mae")},
            "median": {
                name: float(np.median([frame[name] for frame in frames]))
                for name in ("cosine", "relative_l2", "mae")
            },
        },
    }


def kernel_stage(name):
    if name in ("copy", "actions_to_host"):
        return "copy/transfer"
    if name.startswith("vision_"):
        return "vision"
    if name.startswith("prefix_"):
        return "language_prefix"
    if name.startswith("expert_"):
        return "action_expert"
    raise ValueError(f"Unexpected fused kernel: {name}")


def profile_launches(model, observations, noise, raw_actions):
    import torch
    from flash_rt.models.pi05 import pipeline_rtx_fused_nvfp4 as pipeline
    from flash_rt.runtime.kernel_graph import StreamLaunches

    class TimedLaunches(StreamLaunches):
        def __init__(self, stream):
            super().__init__(stream.cuda_stream)
            self.event_stream = stream
            self.events = []

        def add(self, kernel, *, after=(), grid=None, **arguments):
            start = torch.cuda.Event(enable_timing=True, external=True)
            end = torch.cuda.Event(enable_timing=True, external=True)
            start.record(self.event_stream)
            super().add(kernel, after=after, grid=grid, **arguments)
            end.record(self.event_stream)
            self.events.append((kernel.name, start, end))

    stream = torch.cuda.Stream(model.device)
    launches = TimedLaunches(stream)
    layout = pipeline.Layout(model.current_prompt_len)
    _, tables = model._prompt_pipeline_cache[layout.rows - 512]
    buffers = {name: tensor.data_ptr() for name, tensor in model._buffers.items()}
    prompt = {name: tensor.data_ptr() for name, tensor in tables.items()}
    host = model._host
    addresses = {"inputs": host.input_address(0), "actions": host.output_address, "done": host.done_address}

    # Capture serial launches with external event nodes to keep Python submission time out of the intervals.
    graph = torch.cuda.CUDAGraph()
    torch.cuda.synchronize()
    with torch.cuda.graph(graph, stream=stream):
        pipeline.policy(launches, model._kernels, buffers, model._arguments, prompt, layout, host=addresses)

    elapsed = []
    spans = []
    for i, observation in enumerate(observations):
        # Inference refreshes the pinned host inputs used by the stream replay.
        model.infer(observation, noise=noise)
        model._stream.synchronize()
        with torch.cuda.stream(stream):
            graph.replay()
        stream.synchronize()
        replayed = model._buffers["a_x"].view(torch.float32).view(10, 32).cpu().numpy()
        np.testing.assert_array_equal(replayed, raw_actions[i])
        elapsed.append([start.elapsed_time(end) for _, start, end in launches.events])
        spans.append(launches.events[0][1].elapsed_time(launches.events[-1][2]))

    samples = np.asarray(elapsed, dtype=np.float64)
    if not np.isfinite(samples).all() or (samples <= 0).any():
        raise RuntimeError("Invalid per-launch CUDA event timings")
    per_kernel = {}
    per_stage = {stage: np.zeros(len(observations)) for stage in STAGES}
    ordered = []
    for i, (name, _, _) in enumerate(launches.events):
        stage = kernel_stage(name)
        ordered.append({"index": i, "kernel": name, "stage": stage, "ms_by_frame": samples[:, i].tolist()})
        per_kernel.setdefault(name, []).append(i)
        per_stage[stage] += samples[:, i]
    kernel_stats = {}
    for name, indices in per_kernel.items():
        times = samples[:, indices]
        totals = times.sum(axis=1)
        kernel_stats[name] = {
            "stage": kernel_stage(name),
            "launches_per_frame": len(indices),
            "mean_total_ms_per_frame": float(totals.mean()),
            "total_ms_by_frame": totals.tolist(),
            "mean_ms_per_launch": float(times.mean()),
            "min_ms_per_launch": float(times.min()),
            "max_ms_per_launch": float(times.max()),
        }

    return {
        "per_stage_ms": {stage: float(times.mean()) for stage, times in per_stage.items()},
        "per_kernel_ms": kernel_stats,
        "profile": {
            "method": "CUDA events immediately before and after each serial StreamLaunches call, captured and replayed on one stream",
            "caveat": "Serialized with event instrumentation. The production graph uses programmatic dependent launches and overlaps work.",
            "stage_definition": "Input/output transfer kernels only in copy/transfer; prefix cache packing in language_prefix.",
            "aggregation": "One replay per frame; per-stage totals are means of the sum of launch intervals per frame.",
            "launches_per_frame": len(ordered),
            "serial_event_span_ms_by_frame": spans,
            "per_stage_ms_by_frame": {stage: times.tolist() for stage, times in per_stage.items()},
            "launches": ordered,
            "raw_replay_bitwise_matches_fused_graph": True,
        },
    }


def diagnostics(args, expected_kernel_hash):
    import torch
    from flash_rt import flash_rt_kernels
    from flash_rt.core.utils.actions import unnormalize_actions
    from flash_rt.frontends.torch.pi05_rtx_fused_nvfp4 import Pi05TorchFrontendRtxFusedNvfp4

    if sha256(Path(flash_rt_kernels.__file__)) != expected_kernel_hash:
        raise RuntimeError("Diagnostics loaded a different FlashRT kernel binary")
    observations = load_observations(args.observations)
    with np.load(args.reference, allow_pickle=False) as file:
        reference = dict(file)
    if str(reference["prompt_text"]) != PROMPT:
        raise ValueError("Reference prompt differs from the benchmark prompt")
    np.testing.assert_array_equal(reference["prompt_ids"], tokenize(args.checkpoint))
    noise = reference["noise"]
    expected_noise = torch.randn(10, 32, generator=torch.Generator().manual_seed(SEED)).numpy()
    np.testing.assert_array_equal(noise, expected_noise)

    os.environ["FLASH_RT_PALIGEMMA_TOKENIZER"] = str(args.checkpoint / "paligemma_tokenizer.model")
    torch.manual_seed(SEED)
    model = Pi05TorchFrontendRtxFusedNvfp4(args.checkpoint, num_views=2)
    model.set_prompt(PROMPT)
    np.testing.assert_array_equal(model._tokens[:model.current_prompt_len], reference["prompt_ids"])
    model.calibrate(observations)
    for name in ("q01", "q99", "mean", "std"):
        stats = np.asarray(model.norm_stats["actions"][name], dtype=np.float32)
        np.testing.assert_array_equal(stats, reference[f"action_{name}"])

    ref_raw = reference["raw_actions"]
    ref_robot = reference["robot_actions"]
    np.testing.assert_array_equal(unnormalize_actions(ref_raw, model.norm_stats)[..., :7], ref_robot)
    np.testing.assert_array_equal(robot_actions(ref_raw, reference), ref_robot)
    raw = []
    robot = []
    for observation in observations:
        action = model.infer(observation, noise=noise)["actions"]
        model._stream.synchronize()
        current_raw = model._buffers["a_x"].view(torch.float32).view(10, 32).cpu().numpy()
        repeat = model.infer(observation, noise=noise)["actions"]
        model._stream.synchronize()
        repeat_raw = model._buffers["a_x"].view(torch.float32).view(10, 32).cpu().numpy()
        np.testing.assert_array_equal(action, repeat)
        np.testing.assert_array_equal(current_raw, repeat_raw)
        np.testing.assert_array_equal(action, unnormalize_actions(current_raw, model.norm_stats)[..., :7])
        raw.append(current_raw)
        robot.append(action)

    raw = np.stack(raw)
    robot = np.stack(robot)
    for name, array, expected_shape in (
        ("reference raw", ref_raw, (8, 10, 32)),
        ("reference robot", ref_robot, (8, 10, 7)),
        ("fused raw", raw, (8, 10, 32)),
        ("fused robot", robot, (8, 10, 7)),
    ):
        if array.shape != expected_shape or array.dtype != np.float32 or not np.isfinite(array).all():
            raise ValueError(f"Invalid {name} actions: {array.shape}, {array.dtype}")

    accuracy = {
        "frames": len(observations),
        "seed": SEED,
        "prompt_ids": reference["prompt_ids"].tolist(),
        "reference_sha256": sha256(args.reference),
        "deterministic_repeat": True,
        "all_finite": True,
        "unnormalization_bitwise_matches_flashrt": True,
        "robot": summarize_accuracy(robot, ref_robot),
        "raw": summarize_accuracy(raw[..., :7], ref_raw[..., :7]),
    }
    metrics = accuracy["robot"]["aggregate"]
    accuracy["acceptance"] = {
        "mean_cosine_at_least_0_98": metrics["mean"]["cosine"] >= 0.98,
        "median_cosine_at_least_0_995": metrics["median"]["cosine"] >= 0.995,
        "median_relative_l2_at_most_0_05": metrics["median"]["relative_l2"] <= 0.05,
        "mean_mae_at_most_0_035": metrics["mean"]["mae"] <= 0.035,
    }
    print(f"Accuracy on {len(observations)} frames: {json.dumps(metrics)}", flush=True)
    return {"accuracy_vs_fp32": accuracy, **profile_launches(model, observations, noise, raw)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--observations", type=Path, default=REFERENCE_DIR / "pi05_libero.npz")
    parser.add_argument("--reference", type=Path, default=REFERENCE_DIR / "reference_fp32.npz")
    parser.add_argument("--flashrt", type=Path, default=FLASHRT)
    parser.add_argument("--flagtree", type=Path, default=FLAGTREE)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    for name in ("checkpoint", "observations", "reference", "flashrt", "flagtree", "output"):
        setattr(args, name, getattr(args, name).resolve())

    if git_head(args.flashrt) != FLASHRT_REV:
        raise RuntimeError(f"FlashRT checkout must be at {FLASHRT_REV}")
    if not args.reference.is_file():
        raise FileNotFoundError(args.reference)
    env = {**os.environ, "FLASH_RT_PALIGEMMA_TOKENIZER": str(args.checkpoint / "paligemma_tokenizer.model")}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    runs_dir = Path(tempfile.mkdtemp(prefix=f"{args.output.stem}-flashrt-", dir=args.output.parent))
    before = gpu_snapshot()
    commands, reports = measure_e2e(args, runs_dir, env)
    after = gpu_snapshot()
    report = {
        "command": commands[0],
        "commands": commands,
        "runs": [1000.0 / row["p50_ms"] for row in reports],
        "runs_ms": [row["p50_ms"] for row in reports],
        "unit": "Hz",
        "software": f"flashrt@{FLASHRT_REV}",
        "environment": {
            "gpu": before["name"],
            "driver": before["driver_version"],
            "torch": reports[0]["torch"],
            "flagtree": git_head(args.flagtree),
            "cuda": reports[0]["cuda"],
            "gpu_uuid": before["uuid"],
            "build_flags": ["-DGPU_ARCH=120", "-DFLASHRT_ENABLE_PI05_FUSED_NVFP4=ON"],
            "gpu_before_timing": before,
            "gpu_after_timing": after,
        },
        "boundary": reports[0]["boundary"],
        "timing_run_directory": str(runs_dir),
        "timing_runs": reports,
        **{f"{key}_runs": [row[key] for row in reports] for key in ("p50_ms", "p95_ms", "mean_ms", "min_ms")},
    }
    print("Starting the separate accuracy and CUDA-event profiling pass", flush=True)
    report.update(diagnostics(args, reports[0]["kernel_sha256"]))
    report["numerics"] = "pass" if all(report["accuracy_vs_fp32"]["acceptance"].values()) else "fail"
    write_json(args.output, report)
    full_report = args.reference.with_name("sota_flashrt_fused.json")
    write_json(full_report, report)
    print(f"Wrote {args.output} and {full_report}", flush=True)


if __name__ == "__main__":
    main()
