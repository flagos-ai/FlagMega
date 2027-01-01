# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Trace the final prefill chunk of each MiniCPM-o 5.5 workload."""

import argparse
import os
import re
import sqlite3
from bisect import bisect_right
from collections import defaultdict
from contextlib import ExitStack
from math import prod
from pathlib import Path
from time import perf_counter_ns
from unittest.mock import patch

from collect_expert_profile import PROMPTS, check_logits, read_json, run_metadata, verify_artifact, write_json

SIZES = (1024, 2048, 16384, 65536, 262144)
DEVICE_CATEGORIES = {"kernel", "gpu_memcpy", "gpu_memset"}
COLD_WEIGHTS = "flagmega.cold_expert_weights_h2d"
COLD_MAPS = "flagmega.cold_expert_maps_h2d"


def elapsed_ms(start_ns):
    return (perf_counter_ns() - start_ns) / 1_000_000


def classify(tags, name):
    choices = (
        ("ragged_paged_attention/sm120_flash", "gqa_flashattention"),
        ("update_paged_attention_kv_cache", "gqa_kv_write_and_metadata"),
        ("gated_delta_net/sm120_chunked_wy", "gdn_chunked_wy"),
        ("quantized_matmul/sm120_q6_k", "q6_k_dense"),
        ("routed_nvfp4_mlp", "routed_nvfp4_moe"),
        ("moe_route/", "moe_routing_and_resolution"),
        ("moe_router", "moe_routing_and_resolution"),
        ("moe_bank_", "moe_routing_and_resolution"),
        ("quantized_matmul/sm120_nvfp4", "shared_nvfp4_mlp"),
        ("quantize_nvfp4", "shared_nvfp4_mlp"),
    )
    for tag, group in choices:
        if tag in tags:
            return group
    if "clock_warmup" in name or "staged_clock_rows" in name:
        return "expert_clock_admission"
    if "q8_0_rows" in name:
        return "host_row_dequant"
    return "other_kernels"


def kernel_inventory(artifact, bucket):
    codegen = bucket["codegen"]
    tags = defaultdict(set)
    source_paths = {entry["symbol"]: entry["source"] for entry in codegen["program_sources"]}
    for symbol, path in source_paths.items():
        source = (artifact / path).read_text()
        for call in re.findall(r"# tir.call (.*?) \(local_shard\)", source):
            tags[symbol].add(call)
    for kernel in codegen["kernels"]:
        tags[kernel["entry_symbol"]].update(kernel["calls"])
    return tags


def kernel_tags(inventory, name):
    symbol = re.search(r"flagmega_main_program_\d+\w*", name)
    if symbol is None:
        return ()
    key = symbol[0]
    return tuple(sorted(inventory.get(key, inventory.get(re.sub(r"_stage_\d+$", "", key), ()))))


def merged_duration_us(events):
    intervals = sorted((event["ts"], event["ts"] + event["dur"]) for event in events)
    end = float("-inf")
    total = 0.0
    for start, stop in intervals:
        total += max(0.0, stop - max(start, end))
        end = max(end, stop)
    return total


def cold_copy_correlations(events):
    markers = defaultdict(list)
    for event in events:
        if event.get("name") in (COLD_WEIGHTS, COLD_MAPS) and event.get("ph") == "X":
            markers[(event["pid"], event["tid"])].append(event)
    starts = {}
    for thread, group in markers.items():
        group.sort(key=lambda item: item["ts"])
        starts[thread] = [event["ts"] for event in group]
    correlations = {}
    for event in events:
        if event.get("cat") not in {"cuda_runtime", "cuda_driver"} or "Memcpy" not in event["name"]:
            continue
        thread = (event["pid"], event["tid"])
        start_times = starts.get(thread)
        if not start_times:
            continue
        index = bisect_right(start_times, event["ts"]) - 1
        if index >= 0:
            marker = markers[thread][index]
            if event["ts"] <= marker["ts"] + marker["dur"] and "correlation" in event.get("args", {}):
                correlations[event["args"]["correlation"]] = marker["name"]
    return correlations


def copy_group(event, correlations):
    if event["cat"] == "gpu_memset":
        return "other_device_memory"
    name = event["name"]
    marked = correlations.get(event.get("args", {}).get("correlation"))
    if "HtoD" in name and marked is not None:
        return "cold_expert_weights_h2d" if marked == COLD_WEIGHTS else "cold_expert_maps_h2d"
    if "HtoD" in name:
        return "other_h2d"
    if "DtoH" in name:
        return "d2h"
    if "DtoD" in name:
        return "d2d"
    return "other_device_memory"


def trace_events(database, size):
    with sqlite3.connect(f"{database.resolve().as_uri()}?mode=ro", uri=True) as db:
        window, = db.execute(
            "SELECT start, end FROM NVTX_EVENTS WHERE text = ?",
            (f"flagmega.final_chunk.p{size}",),
        )
        kernels = db.execute(
            """SELECT k.start, k.end, s.value FROM CUPTI_ACTIVITY_KIND_KERNEL k
               JOIN StringIds s ON s.id = k.demangledName WHERE k.start BETWEEN ? AND ?""",
            window,
        ).fetchall()
        copies = db.execute(
            """SELECT m.start, m.end, m.copyKind, m.correlationId, m.bytes
               FROM CUPTI_ACTIVITY_KIND_MEMCPY m WHERE m.start BETWEEN ? AND ?""",
            window,
        ).fetchall()
        memset_table = db.execute(
            "SELECT 1 FROM sqlite_master WHERE name = 'CUPTI_ACTIVITY_KIND_MEMSET'",
        ).fetchone()
        memsets = [] if not memset_table else db.execute(
            "SELECT start, end, bytes FROM CUPTI_ACTIVITY_KIND_MEMSET WHERE start BETWEEN ? AND ?",
            window,
        ).fetchall()
        apis = db.execute(
            """SELECT r.start, r.end, s.value, r.globalTid, r.correlationId FROM CUPTI_ACTIVITY_KIND_RUNTIME r
               JOIN StringIds s ON s.id = r.nameId WHERE r.start BETWEEN ? AND ?""",
            window,
        ).fetchall()
        markers = db.execute(
            "SELECT start, end, text, globalTid FROM NVTX_EVENTS WHERE start BETWEEN ? AND ? AND text IN (?, ?)",
            (*window, COLD_WEIGHTS, COLD_MAPS),
        ).fetchall()

    def event(start, end, name, cat, *, tid=None, correlation=None, size=0):
        return {
            "ts": start / 1000,
            "dur": (end - start) / 1000,
            "name": name,
            "cat": cat,
            "ph": "X",
            "pid": 0,
            "tid": tid,
            "args": {"correlation": correlation, "bytes": size},
        }

    directions = {1: "HtoD", 2: "DtoH", 8: "DtoD"}
    return [
        *(event(start, end, name, "kernel") for start, end, name in kernels),
        *(event(start, end, directions.get(kind, str(kind)), "gpu_memcpy", correlation=correlation, size=nbytes)
          for start, end, kind, correlation, nbytes in copies),
        *(event(start, end, "memset", "gpu_memset", size=nbytes) for start, end, nbytes in memsets),
        *(event(start, end, name, "cuda_runtime", tid=tid, correlation=correlation)
          for start, end, name, tid, correlation in apis),
        *(event(start, end, name, "nvtx", tid=tid) for start, end, name, tid in markers),
    ]


def summarize(events, inventory, copy_counters):
    correlations = cold_copy_correlations(events)
    device = [event for event in events if event.get("cat") in DEVICE_CATEGORIES and event.get("ph") == "X"]
    kernels = defaultdict(list)
    phases = defaultdict(list)
    operators = defaultdict(list)
    for event in device:
        name = event["name"]
        if event["cat"] == "kernel":
            tags = kernel_tags(inventory, name)
            phase = classify(" ".join(tags), name)
            kernels[(name, phase, tags)].append(event)
            operators[(phase, tags or (name,))].append(event)
        else:
            phase = copy_group(event, correlations)
        phases[phase].append(event)

    def totals(group):
        return {
            "calls": len(group),
            "device_ms": sum(event["dur"] for event in group) / 1000,
            "active_union_ms": merged_duration_us(group) / 1000,
        }

    kernel_rows = [
        {"kernel": name, "phase": phase, "artifact_calls": tags, **totals(group)}
        for (name, phase, tags), group in kernels.items()
    ]
    operator_rows = [
        {"phase": phase, "artifact_calls": tags, **totals(group)}
        for (phase, tags), group in operators.items()
    ]
    kernel_rows.sort(key=lambda row: -row["device_ms"])
    operator_rows.sort(key=lambda row: -row["device_ms"])

    cpu_sync = [
        event for event in events
        if event.get("cat") in {"cuda_runtime", "cuda_driver"}
        and re.search(r"(Event|Stream|Device|Ctx)Synchronize", event["name"])
        and event.get("ph") == "X"
    ]
    phase_rows = {
        name: {
            **totals(group),
            "bytes": sum(event.get("args", {}).get("bytes", 0) for event in group),
        }
        for name, group in phases.items()
    }
    cold = phases["cold_expert_weights_h2d"] + phases["cold_expert_maps_h2d"]
    kernel_events = [event for event in device if event["cat"] == "kernel"]
    for marker, phase in ((COLD_WEIGHTS, "cold_expert_weights_h2d"), (COLD_MAPS, "cold_expert_maps_h2d")):
        captured = phase_rows.get(phase, {}).get("bytes", 0)
        submitted = copy_counters[marker]["bytes"]
        if captured != submitted:
            raise RuntimeError(f"{phase}: correlated trace has {captured} bytes, runtime submitted {submitted}.")
    flash_calls = phase_rows.get("gqa_flashattention", {}).get("calls")
    if flash_calls != 10 or not kernel_rows:
        raise RuntimeError(f"Expected 10 GQA FlashAttention launches, profiler observed {flash_calls}.")
    return {
        "device_phases": phase_rows,
        "operators": operator_rows,
        "kernels": kernel_rows,
        "top_10_kernels": kernel_rows[:10],
        "device_active_union_ms": merged_duration_us(device) / 1000,
        "kernel_active_union_ms": merged_duration_us(kernel_events) / 1000,
        "cold_h2d_without_kernel_overlap_ms": (
            merged_duration_us(cold + kernel_events) - merged_duration_us(kernel_events)
        ) / 1000,
        "cpu_cuda_synchronization_api_union_ms": merged_duration_us(cpu_sync) / 1000,
        "cold_expert_copy_submissions": copy_counters,
    }


def full_request_gqa(database, previous_size, size, inventory, expected_calls):
    with sqlite3.connect(f"{database.resolve().as_uri()}?mode=ro", uri=True) as db:
        rows = db.execute(
            """SELECT s.value, k.end - k.start FROM CUPTI_ACTIVITY_KIND_KERNEL k
               JOIN StringIds s ON s.id = k.demangledName
               WHERE k.start BETWEEN
                   (SELECT end FROM NVTX_EVENTS WHERE text = ?) AND
                   (SELECT end FROM NVTX_EVENTS WHERE text = ?)""",
            (f"flagmega.final_chunk.p{previous_size}", f"flagmega.final_chunk.p{size}"),
        )
        durations = [
            duration for name, duration in rows
            if classify(" ".join(kernel_tags(inventory, name)), name) == "gqa_flashattention"
        ]
    if len(durations) != expected_calls:
        raise RuntimeError(f"P={size}: expected {expected_calls} full-request GQA launches, got {len(durations)}.")
    return {"calls": len(durations), "device_ms": sum(durations) / 1_000_000}


def merge_measurements(artifact, output, trace_db, traced_path, controls_path):
    traced = read_json(traced_path)
    controls = None if controls_path is None else read_json(controls_path)
    manifest = read_json(artifact / "artifact.json")
    buckets = {bucket["id"]: bucket for bucket in manifest["buckets"]}
    manifest_hash = traced["metadata"]["artifact_manifest_sha256"]
    if controls is not None and manifest_hash != controls["metadata"]["artifact_manifest_sha256"]:
        raise RuntimeError("Traces and controls used different baseline artifacts.")
    traced["trace_database"] = str(trace_db)
    traced["device_profiler"] = "Nsight Systems CUDA activities, tracing individual CUDA graph nodes"
    previous = None
    for key, trace in traced["workloads"].items():
        run = trace["traced_request"]
        last = run["chunks"][-1]
        inventory = kernel_inventory(artifact, buckets[last["bucket"]])
        phases = summarize(trace_events(trace_db, key), inventory, trace["cold_expert_copy_submissions"])
        phases["device_inactive_within_chunk_ms"] = last["cuda_elapsed_ms"] - phases["device_active_union_ms"]
        trace["last_chunk_breakdown"] = phases
        if previous is not None and len({row["bucket"] for row in run["chunks"]}) == 1:
            trace["full_request_gqa"] = full_request_gqa(trace_db, previous, key, inventory, 10 * len(run["chunks"]))
        if controls is not None:
            merge_controls(key, trace, controls["workloads"][key]["untraced_requests"])
        previous = key
    write_json(output, traced)


def merge_controls(key, trace, plain):
    runs = [*plain, trace["traced_request"]]
    if len({request["first_token_id"] for request in runs}) != 1:
        raise RuntimeError(f"P={key}: traced and untraced requests produced different next tokens.")
    signatures = {
        tuple((row["tokens"], row["bucket"]) for row in request["chunks"])
        for request in runs
    }
    if len(signatures) != 1:
        raise RuntimeError(f"P={key}: traced and untraced requests used different chunk plans.")
    trace["untraced_requests"] = plain


class PrefillWindow:
    """Measure chunks through host-staged prefill with its normal chunk scheduler."""

    def __init__(self, torch, runtime, prompt_tokens, trace):
        self.torch = torch
        self.runtime = runtime
        self.prompt_tokens = prompt_tokens
        self.trace = trace
        self.commit = runtime._decode._prefill_rows_commit
        self.gather = runtime._decode._prefill_rows_host
        self.chunk = runtime._prefill_chunk
        self.chunks = []
        self.gathers = []
        self.profiling = False
        self.copy_counters = {name: {"bytes": 0, "calls": 0} for name in (COLD_WEIGHTS, COLD_MAPS)}

    def install(self, stack):
        stack.enter_context(patch.object(self.runtime._decode, "_prefill_rows_commit", self.commit_rows))
        stack.enter_context(patch.object(self.runtime._decode, "_prefill_rows_host", self.gather_rows))
        stack.enter_context(patch.object(self.runtime, "_prefill_chunk", self.run_chunk))
        if self.trace:
            from flagmega.runtime.offload.stager import ColdExpertPrefillStager

            original = ColdExpertPrefillStager._copy_to_device

            def copy(stager, dst, src, nbytes, stream):
                if not self.profiling:
                    return original(stager, dst, src, nbytes, stream)
                kind = COLD_WEIGHTS if nbytes >= stager.slot_bytes else COLD_MAPS
                counters = self.copy_counters[kind]
                counters["bytes"] += nbytes
                counters["calls"] += 1
                with self.torch.cuda.nvtx.range(kind):
                    return original(stager, dst, src, nbytes, stream)

            stack.enter_context(patch.object(ColdExpertPrefillStager, "_copy_to_device", copy))

    def gather_rows(self, tokens, *args, **kwargs):
        start = perf_counter_ns()
        result = self.gather(tokens, *args, **kwargs)
        self.gathers.append({"tokens": tokens.numel(), "host_ms": elapsed_ms(start)})
        return result

    def commit_rows(self, views, extent, state, *args, **kwargs):
        count = prod(views[0][3])
        last = state.length + count == self.prompt_tokens
        torch = self.torch
        if last and self.trace:
            # Earlier chunks and their copy streams have retired at the start of the trace.
            torch.cuda.synchronize()
            torch.cuda.nvtx.range_push(f"flagmega.final_chunk.p{self.prompt_tokens}")
            self.profiling = True
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        start.record()
        wall_start = perf_counter_ns()
        result = self.commit(views, extent, state, *args, **kwargs)
        self.chunks.append({
            "ctx_before": state.length,
            "ctx_after": state.length + count,
            "tokens": count,
            "row_commit_host_ms": elapsed_ms(wall_start),
            "_events": (start, end),
            "_start_ns": wall_start,
        })
        return result

    def run_chunk(self, logits, next_token, chunk, ids, rows, state, context_size, **kwargs):
        row = self.chunks[-1]
        row["bucket"] = self.runtime.select_bucket({"tokens": chunk.numel()})
        result = self.chunk(logits, next_token, chunk, ids, rows, state, context_size, **kwargs)
        row["_events"][1].record()
        row["host_submission_ms"] = elapsed_ms(row.pop("_start_ns"))
        if self.profiling:
            self.finish_trace(row)
        return result

    def finish_trace(self, row):
        wait = perf_counter_ns()
        row["_events"][1].synchronize()
        row["host_completion_wait_ms"] = elapsed_ms(wait)
        self.profiling = False
        self.torch.cuda.nvtx.range_pop()

    def report(self, first_ms, token_id):
        for row, gather in zip(self.chunks, self.gathers, strict=True):
            start, end = row.pop("_events")
            row["cuda_elapsed_ms"] = start.elapsed_time(end)
            row["host_row_gather_ms"] = gather["host_ms"]
        if not self.chunks or self.chunks[-1]["ctx_after"] != self.prompt_tokens:
            raise RuntimeError("Final chunk did not reach requested context length.")
        return {
            "first_host_visible_token_ms": first_ms,
            "prefill_tokens_per_s": 1000 * self.prompt_tokens / first_ms,
            "first_token_id": token_id,
            "chunks": self.chunks,
        }


def run_request(torch, runtime, state, outputs, prompt, trace=False):
    logits, next_token = outputs
    runtime.reset_state(state, preserve_graphs=True)
    torch.cuda.synchronize()
    window = PrefillWindow(torch, runtime, len(prompt), trace)
    with ExitStack() as stack:
        window.install(stack)
        start = perf_counter_ns()
        runtime.prefill_into(logits, next_token, prompt, state)
        token_id = runtime.read_next_token(next_token, state)
        first_ms = elapsed_ms(start)
    check_logits(torch, logits, next_token, token_id)
    return window.report(first_ms, token_id), window.copy_counters


def numerical_gate(torch, runtime, state, outputs, prompt):
    logits, token = outputs
    runtime.prefill_into(logits, token, prompt, state)
    check_logits(torch, logits, token, runtime.read_next_token(token, state))
    next_token = torch.empty_like(token)
    runtime.run_into(logits, next_token, token, state)
    check_logits(torch, logits, next_token, runtime.read_next_token(next_token, state))


def measure_workload(torch, runtime, state, outputs, prompt, *, trace, controls):
    size = len(prompt)
    if trace:
        print(f"P={size}: start traced request", flush=True)
        traced, copies = run_request(torch, runtime, state, outputs, prompt, trace=True)
        last = traced["chunks"][-1]
        print(f"P={size}: traced final {last['tokens']} tokens in {last['cuda_elapsed_ms']:.3f} ms", flush=True)
        return {
            "prompt_tokens": size,
            "traced_request": traced,
            "cold_expert_copy_submissions": copies,
        }
    plain = []
    for index in range(controls):
        print(f"P={size}: start untraced control {index + 1}", flush=True)
        run, _ = run_request(torch, runtime, state, outputs, prompt)
        plain.append(run)
        print(f"P={size}: control {index + 1} TTFT {run['first_host_visible_token_ms']:.3f} ms", flush=True)
    return {"prompt_tokens": size, "untraced_requests": plain}


def main():
    import torch

    from flagmega.runtime import load

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--verify-evidence", type=Path)
    parser.add_argument("--sizes", nargs="+", type=int, choices=SIZES, default=SIZES)
    parser.add_argument("--nsys", action="store_true", help="Mark final chunks for Nsight Systems.")
    parser.add_argument("--nsys-db", type=Path, help="Merge an exported Nsight Systems SQLite trace.")
    parser.add_argument("--traced-json", type=Path)
    parser.add_argument("--controls-json", type=Path)
    parser.add_argument("--controls", type=int, default=1)
    args = parser.parse_args()
    if args.nsys_db is not None:
        if args.traced_json is None:
            parser.error("--nsys-db requires --traced-json")
        merge_measurements(args.artifact, args.output, args.nsys_db, args.traced_json, args.controls_json)
        return
    if args.controls < 1:
        parser.error("--controls must be positive")
    if os.environ.get("FLAGMEGA_EXPERT_PROFILE"):
        parser.error("Use the unmodified baseline residency for profiling.")
    manifest = verify_artifact(args.artifact, args.verify_evidence)
    document = read_json(args.output) if args.output.exists() else {
        "schema": "flagmega.example.prefill-breakdown/v1",
        "metadata": run_metadata(torch, args.artifact, manifest),
        "boundary": (
            "Normal prefill request through its first host-visible token. Device trace covers final "
            "chunk row upload through compute completion, after synchronizing prior chunks. "
            "CPU row gather is timed where it runs and may overlap earlier chunks. The CUDA event "
            "interval includes device waits and submission gaps. Kernel and copy duration sums "
            "can overlap. The inactive interval is the event span less the union of device activity."
        ),
        "inputs": {"short": str(PROMPTS / "prompts_dspark.json"), "long": str(PROMPTS / "prompts_longctx.json")},
        "workloads": {},
    }
    short = read_json(PROMPTS / "prompts_dspark.json")
    long = read_json(PROMPTS / "prompts_longctx.json")
    prompts = {len(ids): ids for ids in [*short.values(), *long.values()]}
    with torch.inference_mode():
        print(f"Loading {args.artifact}", flush=True)
        runtime = load(args.artifact, device="cuda:0", trust_verified=True)
        try:
            state = runtime.create_state()
            outputs = runtime.create_outputs()
            numerical_gate(torch, runtime, state, outputs, short["p32"])
            document["numerics"] = "pass"
            for warmup in (1024, 16384):
                if any(size >= warmup for size in args.sizes):
                    print(f"P={warmup}: warming bucket", flush=True)
                    run_request(torch, runtime, state, outputs, prompts[warmup])
            for size in args.sizes:
                document["workloads"][str(size)] = measure_workload(
                    torch, runtime, state, outputs, prompts[size], trace=args.nsys, controls=args.controls,
                )
                write_json(args.output, document)
        finally:
            runtime.close()


if __name__ == "__main__":
    main()
