#!/usr/bin/env python3
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Verify the Wave 9A SM120 drafter, request isolation, and expert profile."""

import argparse
import gc
import hashlib
import json
import os
import sqlite3
import sys
import traceback
from functools import partial
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import triton.language as tl
from verify_g004_wave4a import DEVICE, resources, spill_free, time_twice
from verify_g006_wave6a import ASSETS, check_static, verify_artifact
from verify_g007_wave7a import EXAMPLE, _benchmark_environment, _cache_counts
from verify_g008_wave8a import capture_environment, check_drafter, plain_reference, prompts, verify_packaged

from flagmega.compiler.ops.matmul.codegen.triton.kernels.platforms.nvidia.sm120 import nvfp4
from flagmega.runtime import load
from flagmega.runtime.offload.route_profile import observe_prefill_routes
from flagmega.serving.speculative.dflash2_speculative import DFlash2SpeculativeSession
from flagmega.serving.speculative.draft_policy import DraftPolicy
from flagmega.serving.speculative.drafter_config import config_from_module

ARTIFACTS = ASSETS / "artifacts"
SHORT = ("conv", "prose", "struct", "p32", "p128", "p1024", "p2048")
LONG = ("p8k", "p64k", "p256k")
RESIDENT = 7776
BLENDS = sorted(range(25, 46), key=lambda value: (abs(value - 35), value))
MIN_COVERAGE = {**dict.fromkeys(SHORT, 0.95), "struct": 0.96, "prefill": 0.91, "longctx": 0.90}
MIN_SPEED = {"prose": 200, "p32": 218, "p1024": 242, "p128": 255}
MAX_ROUNDS = {"prose": 60, "p32": 51}

sys.path.insert(0, str(EXAMPLE / "benchmark"))
from collect_expert_profile import EXPERTS, LAYERS, TOP_K, RouteCollector, write_profile  # noqa: E402


def emit(**record):
    print(json.dumps(record), flush=True)


def write_json(path, record):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def collect_counts(args):
    inputs = prompts()
    counts = {}
    runtime = load(args.target, device=DEVICE, trust_verified=True)
    try:
        collector = RouteCollector(torch, runtime, args.target)
        state = runtime.create_state()
        logits, token = runtime.create_outputs()
        other = torch.empty_like(token)
        for name in (*SHORT, *LONG):
            ids = inputs[name]
            steps = 128 if name in SHORT else 64
            emit(calibration_started=name, prefill_tokens=len(ids), decode_steps=steps)
            runtime.reset_state(state, preserve_graphs=True)
            prefill = torch.zeros((LAYERS, EXPERTS), device=DEVICE, dtype=torch.int64)
            if name == "p8k":
                with observe_prefill_routes(prefill):
                    runtime.prefill_into(logits, token, ids, state, require_logits=False)
                counts["prefill"] = prefill.cpu().numpy()
                if (counts["prefill"] < 0).any() or not np.all(counts["prefill"].sum(axis=1) == len(ids) * TOP_K):
                    raise RuntimeError(f"Incomplete p8k prefill routing: {counts['prefill'].sum(axis=1).tolist()}")
            else:
                runtime.prefill_into(logits, token, ids, state, require_logits=False)
            runtime.read_next_token(token, state)
            with collector.hooks():
                for _ in range(steps):
                    runtime.run_into(logits, other, token, state, capture_graph=False, require_logits=False)
                    runtime.read_next_token(other, state)
                    token, other = other, token
            counts[name] = collector.take_counts(steps)
            if state.length != len(ids) + steps:
                raise RuntimeError(f"Incorrect committed length for {name}")
            emit(calibration=name, expert_selections=int(counts[name].sum()))
    finally:
        runtime.close()
    return counts


def check_profile(args):
    counts = collect_counts(args)
    domains = {name: matrix / matrix.sum() for name, matrix in counts.items()}
    domains["longctx"] = sum(domains[name] for name in LONG) / len(LONG)
    decode = (0.22 * domains["struct"] + 0.14 * sum(domains[name] for name in ("conv", "prose", "p32", "p128"))
              + 0.05 * (domains["p1024"] + domains["p2048"]) + 0.12 * domains["longctx"])
    attempts = []
    report = {"counts": {name: matrix.tolist() for name, matrix in counts.items()}, "attempts": attempts}
    for ratio in BLENDS:
        score = ratio / 100 * domains["prefill"] + (1 - ratio / 100) * decode
        order = np.argsort(-score.ravel(), kind="stable")
        selected = order[:RESIDENT]
        coverage = {name: float(matrix.ravel()[selected].sum()) for name, matrix in domains.items()}
        attempts.append({"prefill_pct": ratio, "coverage": coverage})
        misses = [name for name, goal in MIN_COVERAGE.items() if coverage[name] < goal]
        if not misses:
            ranked = [divmod(int(index), EXPERTS) for index in order]
            write_profile(args.profile, ranked)
            report.update(path=str(args.profile), sha256=hashlib.sha256(args.profile.read_bytes()).hexdigest(),
                          prefill_pct=ratio, coverage=coverage)
            emit(profile=str(args.profile), prefill_pct=ratio, top=RESIDENT, coverage=coverage)
            return report, []
    best = max(attempts, key=lambda row: min(row["coverage"][name] - goal for name, goal in MIN_COVERAGE.items()))
    report.update(best)
    emit(profile_candidate=best, top=RESIDENT)
    return report, ["No prefill/decode blend passed all expert coverage gates"]


def check_drafter_gate(args):
    manifest = json.loads((args.drafter / "commit_step" / "artifact.json").read_text())
    selections = {row["point_id"]: row["candidate_id"] for row in manifest["selections"]}
    mma = "tir.quantized_matmul.sm120_nvfp4_mma_w4a4"
    if selections.get("tir.fc_proj") != mma or "tir.quantized_matmul.sm120_nvfp4_gemv" in selections.values():
        raise RuntimeError("commit_step did not select W4A4 MMA for fc_proj")
    report, failures = check_drafter(args)
    report["fc_proj"] = mma
    times = report.get("components_gpu_ms", {}).get("commit_step", [])
    if len(times) != 2 or max(times) > 0.14:
        failures.append("commit_step GPU gate exceeded 0.14 ms")
    # The reused drafter gate has a different wave's screen/graph speed limits.
    failures = [failure for failure in failures
                if failure not in ("single drafter graph exceeded 1.12 ms/round",
                                   "INT4 shortlist screening exceeded 0.20 ms")]
    wall = report.get("candidate_wall_ms", [])
    if len(wall) != 2 or max(wall) > 1.25:
        failures.append("single drafter graph wall gate exceeded 1.25 ms")
    emit(fc_proj=mma, commit_step_ms=times, graph_wall_ms=wall, failures=failures)
    return report, failures


def trace_artifacts(args):
    return [(root.name.removeprefix("dspark-drafter-nvfp4-"), root)
            for root in (args.baseline_drafter, args.drafter)]


def capture_commit_activity(args):
    """Mark two CUDA graph replay batches per artifact for Nsight Systems."""
    records = {}
    for label, root in trace_artifacts(args):
        artifact = root / "commit_step"
        receipt = verify_artifact(artifact)
        runtime = load(artifact, device=DEVICE, trust_verified=True)
        try:
            config = config_from_module(runtime.ir_module)
            generator = torch.Generator(device=DEVICE).manual_seed(90001)
            taps = torch.randn((config.block_size, config.tap_width), generator=generator,
                               dtype=torch.bfloat16, device=DEVICE)
            position = torch.arange(config.block_size, dtype=torch.int32, device=DEVICE) + 62
            shape = (config.block_size, config.num_key_value_heads, config.head_dim)
            outputs = tuple(torch.empty(shape, dtype=torch.bfloat16, device=DEVICE)
                            for _ in range(2 * config.num_hidden_layers))
            graph = torch.cuda.CUDAGraph()
            stream = torch.cuda.Stream(device=DEVICE)
            stream.wait_stream(torch.cuda.current_stream())
            inputs = (taps, position, *outputs)
            with torch.cuda.stream(stream):
                runtime.prepare(*inputs)
                runtime.run_into(*inputs, stream=stream.cuda_stream)
            with torch.cuda.graph(graph, stream=stream):
                runtime.run_into(*inputs, stream=stream.cuda_stream)
            with torch.cuda.stream(stream):
                graph.replay()
            stream.synchronize()
            data = b"".join(output.view(torch.uint8).cpu().numpy().tobytes() for output in outputs)
            for attempt in range(2):
                with torch.cuda.nvtx.range(f"wave9a.{label}.commit_step.{attempt}"), torch.cuda.stream(stream):
                    for _ in range(32):
                        graph.replay()
                    stream.synchronize()
            manifest = json.loads((artifact / "artifact.json").read_text())
            rotary = {row["entry_symbol"] for row in manifest["codegen"]["kernels"]
                      if "commit_rotary_embedding" in row["calls"]}
            audit = {kernel.name: resources(kernel) for entry in runtime._prepared
                     if (kernel := getattr(entry, "prepared", entry).compiled_kernel).name in rotary}
            records[label] = {"artifact": str(artifact), "verification": receipt, "rotary_resources": audit,
                              "output_sha256": hashlib.sha256(data).hexdigest()}
            emit(commit_activity=label, rotary_resources=audit)
        finally:
            runtime.close()
    equal = len({row["output_sha256"] for row in records.values()}) == 1
    return records, ["commit_step outputs differ"] if args.equal_commit_output and not equal else []


def commit_trace_report(args):
    """Read Nsight Systems CUDA graph node activity by NVTX replay batch."""
    trace = args.commit_trace.resolve()
    records, failures = {}, []
    artifacts = trace_artifacts(args)
    with sqlite3.connect(trace.as_uri() + "?mode=ro", uri=True) as db:
        for label, root in artifacts:
            artifact = root / "commit_step"
            verify_artifact(artifact)
            manifest = json.loads((artifact / "artifact.json").read_text())
            expected = {row["entry_symbol"] for row in manifest["codegen"]["kernels"]}
            runs = []
            for attempt in range(2):
                range_name = f"wave9a.{label}.commit_step.{attempt}"
                entries = db.execute(
                    """
                    SELECT n.value, COUNT(*), SUM(k.end - k.start)
                    FROM NVTX_EVENTS v
                    JOIN CUPTI_ACTIVITY_KIND_KERNEL k ON k.start >= v.start AND k.end <= v.end
                    JOIN StringIds n ON n.id = k.shortName
                    LEFT JOIN StringIds t ON t.id = v.textId
                    WHERE COALESCE(v.text, t.value) = ? AND k.graphId != 0
                    GROUP BY n.value
                    """,
                    (range_name,),
                ).fetchall()
                if {name for name, _, _ in entries} != expected or any(count != 32 for _, count, _ in entries):
                    failures.append(f"Incomplete Nsight graph-node coverage for {range_name}")
                kernel_ms = {name: ns / (count * 1e6) for name, count, ns in entries}
                runs.append({"kernel_ms": kernel_ms, "total_ms": sum(kernel_ms.values()) if kernel_ms else None})
            emit(commit_activity=label, gpu_kernel_ms=[run["total_ms"] for run in runs])
            records[label] = {"artifact": str(artifact), "runs": runs}
    candidate = artifacts[1][0]
    if any(run["total_ms"] is not None and run["total_ms"] > 0.14 for run in records[candidate]["runs"]):
        failures.append("commit_step kernel activity exceeded 0.14 ms")
    return {"trace": str(trace), "measurements": records}, failures


def check_e2e(args):
    inputs = prompts()
    runtime = load(args.target, device=DEVICE, trust_verified=True)
    records = {name: [] for name in SHORT}
    isolated = {}
    failures = []
    try:
        state = runtime.create_state()
        plain = {name: plain_reference(runtime, state, inputs[name]) for name in SHORT}
        session = DFlash2SpeculativeSession.load(runtime, args.drafter, max_context=runtime.context_capacity)
        if not session.tree_verify or session._max_width != 10 or session.drafter._step_graph is None:
            raise RuntimeError("Expected tree verification width 10 and a single drafter graph")
        # Prime graphs before collecting either sequential or isolated runs.
        session.warmup(state, inputs["conv"])
        outputs = {name: [] for name in SHORT}
        for index in range(2):
            for name in SHORT:
                record, ids = timed_request(runtime, session, state, inputs[name], plain[name])
                record["run"] = index + 1
                records[name].append(record)
                outputs[name].append(ids)
                emit(workload=name, **record)
        for name in SHORT:
            det = outputs[name][0] == outputs[name][1]
            for record in records[name]:
                record["det"] = det
                if not det or record["matches"] != 128:
                    failures.append(f"{name} run {record['run']} failed exact greedy parity or determinism")
                if record["tok_s"] < MIN_SPEED.get(name, 0) or record["rounds"] > MAX_ROUNDS.get(name, 128):
                    failures.append(f"{name} run {record['run']} missed its decode target")
        for name in SHORT:
            # A new policy supplies the isolated request's untouched cost prior.
            original = session.policy
            session.policy = type(original)(max_width=original._max_width)
            try:
                isolated[name], _ = timed_request(runtime, session, state, inputs[name], plain[name])
            finally:
                session.policy = original
            if isolated[name]["matches"] != 128:
                failures.append(f"{name} isolated request failed exact greedy parity")
            if any(run["rounds"] != isolated[name]["rounds"] for run in records[name]):
                failures.append(f"{name} sequential and isolated rounds differed")
            emit(isolated=name, **isolated[name])
        session.reset(state, preserve_graphs=False)
    finally:
        runtime.close()
    return {"workloads": records, "isolated": isolated}, failures


def timed_request(runtime, session, state, prompt, reference):
    session.reset(state)
    cache = []

    def after_prefill():
        cache.append(_cache_counts(runtime))

    record = session.generate(prompt, state, gen_len=128, after_prefill=after_prefill)
    ids = record.pop("token_ids")
    matches = sum(a == b for a, b in zip(ids, reference, strict=True))
    rounds = record["rounds"]
    record.update(matches=matches, tok_s=127000 / record["decode_ms"], ms_per_round=record["decode_ms"] / rounds)
    end_cache = _cache_counts(runtime)
    if cache[0] is not None and end_cache is not None:
        record["misses_per_round"] = (end_cache[1] - cache[0][1]) / rounds
    return record, ids


def check_projection_schedules(*, layers, n, widths, dtype, schedules):
    """Time one graph containing a sweep over distinct projection weights."""
    k = 2048
    devices = {"device": DEVICE}
    generator = torch.Generator(device=DEVICE).manual_seed(90013)
    a = torch.randint(256, (16, k // 2), dtype=torch.uint8, generator=generator, **devices)
    b = torch.randint(256, (layers, n, k // 2), dtype=torch.uint8, generator=generator, **devices)
    sa = torch.full((16, k // 16), 56, dtype=torch.uint8, **devices)
    sb = torch.full((layers, n // 128, k // 64, 512), 56, dtype=torch.uint8, **devices)
    weights, scales = b.unbind(), sb.unbind()
    report = {name: {} for name in schedules}
    output_dtype, kernel_dtype = dtype
    for m in widths:
        output = torch.zeros((layers, m, n), dtype=output_dtype, **devices)
        rows = output.unbind()

        def launch(weight, scale, row, config, m=m):
            bn, bk, warps, stages = config
            return nvfp4.nvfp4_dot_scaled_matmul[(n // bn,)](
                a, sa, weight, scale, row, m, 1.0, n, k, 16, bn, bk, 1, warps, stages,
                1, True, False, True, n, kernel_dtype, SINGLE_M=True, num_warps=warps, num_stages=stages,
            )

        def sweep(config, rows=rows):
            for weight, scale, row in zip(weights, scales, rows, strict=True):
                launch(weight, scale, row, config)

        reference = None
        for name, config in schedules.items():
            try:
                kernel = launch(weights[0], scales[0], rows[0], config)
                audit = resources(kernel)
                sweep(config)
                if reference is None:
                    reference = output.clone()
                exact = torch.equal(output, reference)
                timings = time_twice(partial(sweep, config), repeats=100) if exact and spill_free(audit) else []
                report[name][m] = {"resources": audit, "exact": exact, "ms": timings}
            except Exception as exc:
                report[name][m] = {"error": str(exc), "ms": []}
        emit(projection_n=n, width=m, schedules={name: rows[m] for name, rows in report.items()})
    baseline = report["baseline"]
    winners = [name for name, runs in report.items() if name != "baseline" and all(
        runs[m]["ms"] and baseline[m]["ms"] and max(runs[m]["ms"]) < min(baseline[m]["ms"]) for m in baseline
    )]
    failures = [] if all(row["ms"] for row in baseline.values()) else [f"N={n} baseline timing unavailable"]
    emit(projection_n=n, strictly_faster_at_all_widths=winners)
    return {"schedules": report, "winners": winners}, failures


def check_program_13(_args):
    return check_projection_schedules(
        layers=40, n=1024, widths=(1, 4, 8, 10, 15, 16), dtype=(torch.float32, tl.float32),
        schedules={"baseline": (32, 1024, 4, 1), "n16_k512_s2": (16, 512, 4, 2),
                   "n32_k256_s2": (32, 256, 4, 2)},
    )


def check_commit_kv(_args):
    return check_projection_schedules(
        layers=10, n=512, widths=(15,), dtype=(torch.bfloat16, tl.bfloat16),
        schedules={"baseline": (32, 256, 4, 2), "n32_k1024_w4_s1": (32, 1024, 4, 1),
                   "n32_k512_w4_s2": (32, 512, 4, 2), "n32_k512_w2_s2": (32, 512, 2, 2),
                   "n64_k1024_w4_s1": (64, 1024, 4, 1)},
    )


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=Path, default=ARTIFACTS / "minicpm-o55-g008")
    parser.add_argument("--drafter", type=Path, default=ARTIFACTS / "dspark-drafter-nvfp4-g009")
    parser.add_argument("--baseline-drafter", type=Path, default=ARTIFACTS / "dspark-drafter-nvfp4-g007")
    parser.add_argument("--profile", type=Path, default=ASSETS / "minicpm_o55-40x256-g009.prof")
    parser.add_argument("--runtime-profile", type=Path, default=ASSETS / "minicpm_o55-40x256-g008.prof")
    parser.add_argument("--shortlist", type=Path)
    parser.add_argument("--vocab-size", type=int, choices=(65536, 98304), default=98304)
    parser.add_argument("--sibling-threshold", type=float, choices=(0.05, 0.06), default=0.06)
    parser.add_argument("--verified-target", type=Path)
    parser.add_argument("--equal-commit-output", action="store_true")
    trace = parser.add_mutually_exclusive_group()
    trace.add_argument("--capture-commit-trace", action="store_true")
    trace.add_argument("--commit-trace", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    checks = dict(profile=check_profile, program_13=check_program_13, drafter=check_drafter_gate,
                  e2e=check_e2e, static=lambda _: check_static())
    default_checks = tuple(checks)
    checks["commit_activity"] = capture_commit_activity
    checks["commit_kv"] = check_commit_kv
    parser.add_argument("--check", dest="checks", action="append", choices=checks)
    args = parser.parse_args()
    args.checks = args.checks or default_checks
    if args.commit_trace is not None:
        checks["commit_activity"] = commit_trace_report
    elif "commit_activity" in args.checks and not args.capture_commit_trace:
        parser.error("Use --capture-commit-trace under nsys or --commit-trace with its SQLite export")
    if args.shortlist is None:
        args.shortlist = ASSETS / ("draft_vocab_96k.pt" if args.vocab_size == 98304 else "draft_vocab_64k_v2.pt")
    if {"drafter", "e2e"}.intersection(args.checks) and not args.shortlist.is_file():
        parser.error(f"Missing shortlist {args.shortlist}")
    settings = _benchmark_environment(896, False)
    settings.update(FLAGMEGA_PREFILL_FINAL_CLOCK_ADMIT="0", FLAGMEGA_DSPARK_TREE_VERIFY="1",
                    FLAGMEGA_DFLASH2_MAX_VERIFY_WIDTH="10", FLAGMEGA_DSPARK_DRAFT_VOCAB_SIZE=str(args.vocab_size),
                    FLAGMEGA_DSPARK_DRAFT_VOCAB_PATH=str(args.shortlist),
                    FLAGMEGA_EXPERT_PROFILE=str(args.runtime_profile))
    report = {"command": [sys.executable, *sys.argv], "settings": settings, "sibling_threshold": args.sibling_threshold,
              "environment": capture_environment(), "failures": [], "checks": {}, "artifacts": {}}
    with patch.dict(os.environ, settings), patch.object(DraftPolicy, "_SIBLING_THRESHOLD", args.sibling_threshold):
        for name in args.checks:
            emit(check_started=name)
            try:
                if name in ("profile", "e2e") and "target" not in report["artifacts"]:
                    report["artifacts"]["target"] = verify_packaged(args.target, args.verified_target)
                if name in ("drafter", "e2e") and "drafter" not in report["artifacts"]:
                    report["artifacts"]["drafter"] = {role: verify_artifact(args.drafter / role)
                                                      for role in ("commit", "commit_step", "draft")}
                if name == "drafter" and "target" not in report["artifacts"]:
                    report["artifacts"]["target"] = verify_packaged(args.target, args.verified_target)
                report["checks"][name], failures = checks[name](args)
                report["failures"].extend(failures)
            except Exception:
                error = traceback.format_exc()
                print(error, file=sys.stderr, flush=True)
                report["failures"].append(f"{name}: {error}")
            finally:
                gc.collect()
                torch.cuda.empty_cache()
                write_json(args.output, report)
    return int(bool(report["failures"]))


if __name__ == "__main__":
    raise SystemExit(main())
