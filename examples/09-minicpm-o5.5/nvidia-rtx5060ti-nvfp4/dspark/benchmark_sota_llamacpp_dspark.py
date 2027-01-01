#!/usr/bin/env python3
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Benchmark MiniCPM-o 5.5 with llama-server's streaming completion API."""

import argparse
from contextlib import closing, contextmanager
from hashlib import sha256
import http.client
import json
import os
from pathlib import Path
import re
import shlex
import socket
from statistics import median
import subprocess
import sys
from time import monotonic, perf_counter_ns, sleep

from _benchmark_common import (
    GEN_LEN,
    PROMPTS,
    TIMING_FIELDS,
    TOKENIZER,
    VOCAB_SIZE,
    default_gpu,
    gpu_environment,
    nvidia_query,
    read_prompts,
    timing_metrics,
    valid_tokens,
    write_json,
)

HOST = "127.0.0.1"
LLAMA_BIN = Path("/mnt/home-nas/work/repo/llama-cpp-minicpm/build/bin/llama-server")
MODEL_DIR = Path("/mnt/home-nas/resource/ml/models/MiniCPM-o-5_5-GGUF")
MODEL = MODEL_DIR / "MiniCPM-o-5_5-Q4_K_M.gguf"
DRAFT_MODEL = MODEL_DIR / "MiniCPM-o-5_5-VL-only-DSpark-Q8_0.gguf"
OOM_PATTERN = re.compile(r"out of memory|resource allocation failed|failed to allocate|alloc.*failed", re.I)
FIT_CACHE = re.compile(r"common_moe_cache_fit: +--moe-cache-mib +: (\d+)")
SLOT_CONTEXT = re.compile(r"n_ctx_slot = (\d+)")
SPEC_COUNTERS = {
    "draft_n": "llamacpp:spec_decode_num_draft_tokens_total",
    "draft_n_accepted": "llamacpp:spec_decode_num_accepted_tokens_total",
    "verification_steps": "llamacpp:spec_decode_num_drafts_total",
}


def server_command(args, ctx, port):
    command = [
        str(args.llama_bin), "--model", str(args.model), "--n-gpu-layers", "all", "--cpu-moe",
        "--ctx-size", str(ctx), "--batch-size", str(args.batch_size), "--ubatch-size", str(args.ubatch_size),
        "--threads", str(args.threads), "--parallel", "1", "--load-mode", "none", "--fit", "off",
        "--cache-type-k", args.kv_type, "--cache-type-v", args.kv_type, "-fa", "on",
        "--cache-ram", "0", "--no-cache-prompt", "--no-context-shift",
        "--host", HOST, "--port", str(port), "--no-ui", "--metrics",
    ]
    if args.moe_cache_mib == "auto":
        command.extend(["--moe-cache-fit", "--fit-target", str(args.fit_target_mib)])
    else:
        command.extend(["--moe-cache-mib", args.moe_cache_mib])
    if args.override_kv:
        command.extend(["--override-kv", ",".join(args.override_kv)])
    if args.mode == "dspark":
        command.extend([
            "--spec-type", "draft-dspark", "--spec-draft-model", str(args.draft_model),
            "--spec-draft-n-max", "15", "--spec-draft-ngl", "all", "--spec-draft-n-ubatch", "512",
            "--spec-draft-type-k", args.kv_type, "--spec-draft-type-v", args.kv_type,
        ])
    return command


def get(port, path, timeout):
    with closing(http.client.HTTPConnection(HOST, port, timeout=timeout)) as connection:
        connection.request("GET", path)
        with connection.getresponse() as response:
            body = response.read()
            if response.status != 200:
                raise RuntimeError(f"{path} HTTP {response.status}: {body.decode(errors='replace')}")
            return body


@contextmanager
def serve(args, ctx, device, log, report):
    with socket.socket() as listener:
        listener.bind((HOST, 0))
        port = listener.getsockname()[1]
    command = server_command(args, ctx, port)
    report.update(ctx=ctx, server_command=shlex.join(command), server_log=str(log))
    print(report["server_command"], file=sys.stderr, flush=True)
    with log.open("w") as stream, subprocess.Popen(
        command, stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
        env={**os.environ, "CUDA_VISIBLE_DEVICES": device},
    ) as process:
        try:
            deadline = monotonic() + args.startup_timeout
            while monotonic() < deadline:
                if process.poll() is not None:
                    raise RuntimeError(f"llama-server exited with status {process.returncode} during startup.")
                try:
                    get(port, "/health", 1)
                except (OSError, http.client.HTTPException, RuntimeError):
                    sleep(0.25)
                else:
                    break
            else:
                raise TimeoutError(f"llama-server readiness exceeded {args.startup_timeout} seconds.")
            model = json.loads(get(port, "/v1/models", 10))["data"][0]["meta"]
            if model["n_vocab"] != VOCAB_SIZE:
                raise ValueError(f"Unexpected server vocabulary size: {model['n_vocab']}.")
            startup_log = log.read_text(errors="replace")
            slot = SLOT_CONTEXT.search(startup_log)
            if slot is not None:
                report["slot_ctx"] = int(slot[1])
            if args.moe_cache_mib == "auto":
                match = FIT_CACHE.search(startup_log)
                if match is None:
                    raise RuntimeError("llama-server did not report the fitted MoE cache size.")
                report["moe_cache_mib"] = int(match[1])
            else:
                report["moe_cache_mib"] = int(args.moe_cache_mib)
            yield port
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


def verification_counters(port):
    metrics = dict(
        line.split()
        for line in get(port, "/metrics", 10).decode().splitlines()
        if line.split(" ", 1)[0] in SPEC_COUNTERS.values()
    )
    return {field: int(metrics[name]) for field, name in SPEC_COUNTERS.items()}


def stream_events(response):
    data = []
    for line in response:
        if line.startswith(b"data:"):
            data.append(line[5:].strip())
        elif not line.strip() and data:
            timestamp = perf_counter_ns()
            payload = b"\n".join(data)
            data.clear()
            if payload == b"[DONE]":
                break
            yield timestamp, json.loads(payload)


def read_completion(events, prompt_len, gen_len, start_ns):
    token_ids = []
    first_ns = last_ns = None
    for timestamp, event in events:
        if "error" in event:
            raise RuntimeError(f"llama-server returned {event['error']!r}.")
        if event.get("stop"):
            if (
                event.get("stop_type") != "limit" or event.get("tokens_predicted") != gen_len
                or event.get("tokens_evaluated") != prompt_len or not valid_tokens(token_ids, gen_len)
            ):
                raise RuntimeError(
                    f"Unexpected completion: stop={event.get('stop_type')}, "
                    f"predicted={event.get('tokens_predicted')}, streamed={len(token_ids)}, "
                    f"prompt={event.get('tokens_evaluated')}, expected prompt={prompt_len}."
                )
            timings = event["timings"]
            if timings["cache_n"] or timings["prompt_n"] != prompt_len:
                raise RuntimeError(f"Expected a cold prompt KV cache: {timings!r}.")
            return {
                "token_ids": token_ids,
                "timings": timings,
                **timing_metrics(prompt_len, gen_len, start_ns, first_ns, last_ns),
            }
        tokens = event.get("tokens", [])
        if tokens:
            if first_ns is None:
                first_ns = timestamp
            last_ns = timestamp
            token_ids.extend(tokens)
    raise RuntimeError("llama-server closed the SSE stream before the completion event.")


def generate(port, prompt, gen_len, timeout, speculative):
    before = verification_counters(port) if speculative else None
    body = json.dumps({
        "stream": True, "prompt": prompt, "n_predict": gen_len, "temperature": 0.0, "seed": 0,
        "ignore_eos": True, "cache_prompt": False, "return_tokens": True,
    }).encode()
    headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
    with closing(http.client.HTTPConnection(HOST, port, timeout=timeout)) as connection:
        start_ns = perf_counter_ns()
        connection.request("POST", "/completion", body, headers)
        with connection.getresponse() as response:
            if response.status != 200:
                raise RuntimeError(f"/completion HTTP {response.status}: {response.read().decode(errors='replace')}")
            run = read_completion(stream_events(response), len(prompt), gen_len, start_ns)
    if speculative:
        after = verification_counters(port)
        counters = {field: after[field] - before[field] for field in SPEC_COUNTERS}
        for field in ("draft_n", "draft_n_accepted"):
            if counters[field] != run["timings"].get(field, 0):
                raise RuntimeError(f"Speculation counters disagree for {field}: {counters!r}.")
        steps = counters["verification_steps"]
        run.update(counters, mean_accept_length=1 + counters["draft_n_accepted"] / steps if steps else None)
    return run


def configure():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("dspark", "plain"), default="dspark")
    parser.add_argument("--llama-bin", type=Path, default=LLAMA_BIN)
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--draft-model", type=Path, default=DRAFT_MODEL)
    parser.add_argument("--tokenizer", type=Path, default=TOKENIZER)
    parser.add_argument("--moe-cache-mib", default="auto", help="Fixed MiB or auto for llama.cpp's MoE fitter.")
    parser.add_argument("--fit-target-mib", type=int, default=1024)
    context = parser.add_mutually_exclusive_group()
    context.add_argument("--ctx", type=int, default=4096)
    context.add_argument("--ctx-per-workload", action="store_true", help="Round prompt plus generation up to 256 tokens.")
    parser.add_argument("--kv-type", default="f16")
    parser.add_argument("--override-kv", action="append", default=[], metavar="KEY=TYPE:VALUE",
                        help="Pass a runtime GGUF metadata override to llama-server. Repeat for multiple keys.")
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--ubatch-size", type=int, default=2048)
    parser.add_argument("--threads", type=int, default=12)
    parser.add_argument("--device", default=default_gpu(), help="Physical CUDA GPU index or lease UUID.")
    parser.add_argument("--startup-timeout", type=float, default=300)
    parser.add_argument("--request-timeout", type=float, default=900, help="HTTP socket inactivity timeout in seconds.")
    parser.add_argument("--gen-len", type=int, default=GEN_LEN)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--prompts", type=Path, default=PROMPTS)
    parser.add_argument("--workload", action="append", help="Repeat to select workloads from the fixture.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.gen_len < 2 or args.runs < 1 or not 1 <= args.ubatch_size <= args.batch_size:
        parser.error("Require at least two generated tokens, a positive run count, and 1 <= ubatch <= batch.")
    if args.moe_cache_mib != "auto" and not args.moe_cache_mib.isdecimal():
        parser.error("--moe-cache-mib must be auto or a nonnegative integer.")
    prompts = read_prompts(args.prompts, args.workload)
    if not args.ctx_per_workload and max(map(len, prompts.values())) + args.gen_len > args.ctx:
        parser.error("Prompt plus generation exceeds --ctx.")
    return args, prompts


def run_group(args, prompts, ctx, device, report, workloads):
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    if tokenizer.get_vocab_size() != VOCAB_SIZE:
        raise ValueError("Tokenizer vocabulary size does not match the prompt fixtures.")
    speculative = args.mode == "dspark"
    log = args.output.with_suffix(f".ctx{ctx}.server.log")
    with serve(args, ctx, device, log, report) as port:
        warmup = read_prompts(PROMPTS, ["p32"])["p32"]
        warmup_run = generate(port, warmup, args.gen_len, args.request_timeout, speculative)
        report["warmup"] = {"workload": "p32", **warmup_run}
        report["vram_after_warmup_mib"] = int(nvidia_query(device, "memory.used"))
        for name, prompt in prompts.items():
            entry = workloads[name]
            for index in range(args.runs):
                run = generate(port, prompt, args.gen_len, args.request_timeout, speculative)
                run.update(run=index, decoded_text=tokenizer.decode(run["token_ids"], skip_special_tokens=True))
                entry["runs"].append(run)
                print(json.dumps({
                    "workload": name, "run": index, **{field: run[field] for field in TIMING_FIELDS},
                    "mean_accept_length": run.get("mean_accept_length"),
                }), flush=True)
            runs = entry["runs"]
            entry.update(
                status="ok",
                medians={field: median(run[field] for run in runs) for field in TIMING_FIELDS},
                greedy_repeat_match=all(run["token_ids"] == runs[0]["token_ids"] for run in runs),
            )
            lengths = [run["mean_accept_length"] for run in runs if run.get("mean_accept_length") is not None]
            entry["medians"]["mean_accept_length"] = median(lengths) if lengths else None
        report["vram_after_measurements_mib"] = int(nvidia_query(device, "memory.used"))


def main():
    args, prompts = configure()
    env = gpu_environment(args.device, args.llama_bin)
    device = env["gpu_uuid"]
    argv = [sys.executable, *sys.argv[1:]]
    argv.insert(1, sys.argv[0])
    workloads = {name: {"prompt_len": len(ids), "runs": []} for name, ids in prompts.items()}
    document = {
        "engine": "llama.cpp", "mode": args.mode, "target": "nvidia-sm120",
        "command": shlex.join(argv), "environment": env, "modeled_batch_size": 1,
        "model": str(args.model), "draft_model": str(args.draft_model) if args.mode == "dspark" else None,
        "kv_type": args.kv_type, "sampling": "greedy, temperature=0, ignore_eos=true",
        "prompts_path": str(args.prompts), "prompts_sha256": sha256(args.prompts.read_bytes()).hexdigest(),
        "measurement_boundary": "HTTP request start to first streamed token, then first to last streamed token",
        "gen_len": args.gen_len, "decode_intervals": args.gen_len - 1, "requested_runs": args.runs,
        "contexts": {}, "workloads": workloads,
    }
    groups = {}
    for name, ids in prompts.items():
        ctx = ((len(ids) + args.gen_len + 255) // 256) * 256 if args.ctx_per_workload else args.ctx
        groups.setdefault(ctx, {})[name] = ids
        workloads[name]["ctx"] = ctx
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for ctx, group in groups.items():
        report = document["contexts"][str(ctx)] = {}
        try:
            run_group(args, group, ctx, device, report, workloads)
        except (OSError, http.client.HTTPException, RuntimeError, ValueError) as exc:
            log = Path(report["server_log"])
            lines = log.read_text(errors="replace").splitlines() if log.exists() else []
            allocation_errors = [line for line in lines if OOM_PATTERN.search(line)]
            status = "oom" if allocation_errors else "timeout" if isinstance(exc, TimeoutError) else "error"
            error = {"status": status, "error": f"{type(exc).__name__}: {exc}", "allocation_errors": allocation_errors}
            report.update(error)
            for name in group:
                if workloads[name].get("status") != "ok":
                    workloads[name].update(error)
            print(json.dumps({"ctx": ctx, **error}), file=sys.stderr, flush=True)
        else:
            report["status"] = "ok"
        write_json(args.output, document)
    return int(any(entry["status"] != "ok" for entry in workloads.values()))


if __name__ == "__main__":
    sys.exit(main())
