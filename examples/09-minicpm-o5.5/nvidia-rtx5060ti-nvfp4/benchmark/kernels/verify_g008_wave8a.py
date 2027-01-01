#!/usr/bin/env python3
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Verify Wave 8A on the RTX 5060 Ti with the g007 Triton artifacts."""

import argparse
import gc
import hashlib
import json
import os
import subprocess
import sys
import traceback
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

import torch
import triton
from verify_g004_wave4a import DEVICE, resources, spill_free, time_twice
from verify_g006_wave6a import ASSETS, check_static, read_head_weights, verify_artifact
from verify_g007_wave7a import EXAMPLE, _benchmark_environment, _cache_counts

from flagmega.runtime import load
from flagmega.runtime.host_staged import dspark_head, verify_head, verify_state
from flagmega.serving.speculative.compiled_drafter import CompiledDFlash2DrafterRuntime
from flagmega.serving.speculative.dflash2_speculative import DFlash2SpeculativeSession, _pack_slots

ARTIFACTS = ASSETS / "artifacts"
WORKLOADS = ("conv", "prose", "struct", "p32", "p128", "p1024", "p2048", "p8k")
SHORT_MEAN = ("conv", "prose", "struct", "p1024")


@contextmanager
def audit_kernels(module, compiled):
    launch = module.launch_helper_kernel

    def record(symbol, loader, grid, arguments, options, **kwargs):
        kernel = launch(symbol, loader, grid, arguments, options, **kwargs)
        if kernel is None:
            raise RuntimeError(f"Expected an auditable Triton binary for {symbol}")
        key = (symbol, kernel.hash)
        compiled.setdefault(key, kernel)
        return kernel

    with patch.object(module, "launch_helper_kernel", record):
        yield


def usage(kernels):
    return {f"{symbol}/{key[:12]}": resources(kernel) for (symbol, key), kernel in kernels.items()}


def capture_head_rows(args):
    runtime = load(args.target, device=DEVICE, trust_verified=True)
    try:
        state = runtime.create_state()
        logits, token = runtime.create_outputs()
        prompt = prompts()["conv"]
        verify_ids = plain_reference(runtime, state, prompt, length=12)
        runtime.reset_state(state, preserve_graphs=True)
        runtime.prefill_into(logits, token, prompt, state)
        assert runtime.read_next_token(token, state) == verify_ids[0]
        taps = torch.empty((12, 10240), dtype=torch.bfloat16, device=DEVICE)
        output = torch.empty(12, dtype=torch.int32, device=DEVICE)
        fixture = []
        original = runtime._run_verify_head

        def capture(transaction, ids, hidden, *remaining, **options):
            fixture.append(hidden.float().clone())
            original(transaction, ids, hidden, *remaining, **options)

        with patch.object(runtime, "_run_verify_head", capture):
            runtime.verify_into(logits, output, taps, verify_ids, state)
        return fixture[0]
    finally:
        runtime.close()


def check_head(args):
    rows = (torch.load(args.head_fixture, map_location="cpu", weights_only=True)["hidden"][0, :12].float().to(DEVICE)
            if args.head_fixture else capture_head_rows(args))
    codes, scales = read_head_weights(args.target)
    vocab, hidden = codes.shape
    planes = verify_head.head_plane_views(codes)
    baseline = verify_head._alloc_dp4a3_workspace(hidden, vocab, codes.device)
    candidate = verify_head._alloc_dp4a3_workspace(hidden, vocab, codes.device, 12)
    old, new = [torch.empty(12, device=DEVICE, dtype=torch.int32) for _ in range(2)]
    records = {}
    failures = []
    for width in (9, 10, 11, 12):
        def split_run():
            for start in (0, 8):
                end = min(width, start + 8)
                verify_head._launch_dp4a3_chunk(
                    rows[start:end], planes, scales, None, baseline, old[start:end], vocab, hidden,
                )

        run = partial(
            verify_head._launch_dp4a3_chunk, rows[:width], planes, scales, None, candidate, new[:width], vocab, hidden,
        )
        kernels = {}
        split_run()
        with audit_kernels(verify_head, kernels):
            run()
        exact = torch.equal(old[:width], new[:width])
        audit = usage(kernels)
        record = records[width] = {"exact_argmax": exact, "resources": audit}
        if not exact or not all(map(spill_free, audit.values())):
            failures.append(f"verify head M={width} exactness or resource gate")
        if exact and width == 10:
            record.update(baseline_ms=time_twice(split_run, repeats=32), candidate_ms=time_twice(run, repeats=32))
            if max(record["candidate_ms"]) > 1.05:
                failures.append("verify head M=10 exceeded 1.05 ms")
    return records, failures


def check_lazy(_args):
    width, base = 16, 254
    trace = verify_state.VerifyTraceArena(DEVICE, tokens=width, has_index=False, has_ple=False)
    trace.gdn_conv_qkv.normal_(std=0.25)
    trace.gdn_trace_k.normal_(std=0.025)
    trace.gdn_trace_delta.normal_(std=0.025)
    trace.gdn_trace_decay.uniform_(0.9, 1.0)
    initial = torch.randn((30, 32, 128, 128), device=DEVICE) * 0.125
    history = torch.randn((30, 3, 8192), device=DEVICE, dtype=torch.bfloat16)
    cache = torch.randint(256, (3, 10, 2, 258, 2, 256), device=DEVICE, dtype=torch.uint8)
    table = torch.tensor([1, 0, 2], device=DEVICE, dtype=torch.int32)
    config = SimpleNamespace(num_layers=10, num_kv_heads=2, head_dim=256, block_size=256, kv_quant="fp8_e4m3")

    def state():
        paged = SimpleNamespace(kv_caches=cache.clone(), seq_lens=table.new_tensor([base]),
                                block_table=table, config=config)
        return initial.clone(), history.clone(), paged

    kernels = {}
    records, failures = {}, []
    for slots in ((0, 1, 4), (0, 5, 6), (0, 1, 6, 7), (0, 1, 2, 3, 5, 6, 7, 8, 9), (0, 1, 2), (0,)):
        keep = len(slots)
        path = 0 if slots == tuple(range(keep)) else _pack_slots(slots)
        eager, deferred = state(), state()
        with audit_kernels(verify_state, kernels):
            for lazy, (recurrent, conv, paged) in enumerate((eager, deferred)):
                verify_state.verify_commit_fused_960cta(
                    recurrent, conv, None, paged.seq_lens, None, None, None, None, trace,
                    n_keep=keep, lazy_gdn=bool(lazy), accept_path_packed=path, paged=paged,
                )
            words = trace.tree_meta[6:8].tolist()
            pending = ((words[1] & 0xffffffff) << 32) | (words[0] & 0xffffffff)
            staged = torch.equal(deferred[0], initial) and bool((trace.gdn_pending_keep == -keep).all())
            verify_state.flush_pending_gdn(deferred[0], trace, keep)
        exact = all(torch.equal(a, b) for a, b in zip(eager[:2], deferred[:2], strict=True))
        compact = torch.equal(eager[2].kv_caches, deferred[2].kv_caches)
        lengths = (int(eager[2].seq_lens.item()), int(deferred[2].seq_lens.item()))
        cleared = bool((trace.gdn_pending_keep == 0).all())
        records[str(slots)] = {"exact": exact, "max_ulp": 0 if exact else None, "kv_exact": compact,
                               "pending": hex(pending), "lengths": lengths, "markers_cleared": cleared}
        if not (exact and compact and staged and cleared and pending == path and lengths == (base + keep,) * 2):
            failures.append(f"lazy tree commit and replay {slots}")
    audit = usage(kernels)
    if not all(map(spill_free, audit.values())):
        failures.append("lazy tree commit or replay spills")
    return {"paths": records, "resources": audit}, failures


def check_drafter(args):
    weights = read_head_weights(args.target)

    def embedding(ids):
        row = torch.arange(weights[0].shape[1], dtype=torch.float32)
        return ((row[None, :] + torch.as_tensor(ids)[:, None]) % 127 / 64 - 1).to(torch.bfloat16)

    packaged = {}

    def capture_package(path, **options):
        runtime = load(path, **options)
        packaged[path.name] = runtime
        return runtime

    def load_drafter():
        with patch("flagmega.runtime.load", capture_package):
            return CompiledDFlash2DrafterRuntime.load(
                args.drafter, None, None, verify_head_weights=lambda: weights,
                device=DEVICE, host_embedding=embedding,
            )

    with patch.dict(os.environ, {"FLAGMEGA_DSPARK_STEP_GRAPH": "0"}):
        eager = load_drafter()
    graph = load_drafter()
    for drafter in (eager, graph):
        assert drafter.enable_tree()
        drafter.set_max_verify_width(10)
    taps = torch.randn((10, graph.tap_width), dtype=torch.bfloat16, device=DEVICE)
    graph.bind_verify_taps(taps)
    prefix = torch.randn((62, graph.tap_width), dtype=torch.bfloat16, device=DEVICE)
    anchor, commit_pos, slots = 123, graph.window - 2, (0, 1, 4, 6)
    for drafter in (eager, graph):
        drafter.min_pos = commit_pos - len(prefix)
        drafter.commit_taps(prefix, drafter.min_pos)
    position = commit_pos + len(slots)
    warm_anchor = 42
    assert graph.draft_with_confidence(warm_anchor, commit_pos) == eager.draft_with_confidence(warm_anchor, commit_pos)
    view = taps[list(slots)]

    def eager_step():
        eager.commit_after(None, view, commit_pos)
        return eager.draft_with_confidence(anchor, position), eager.tree_candidates()

    callbacks = []

    def graph_step():
        assert graph.queue_verify_taps(taps, slots, commit_pos)
        graph.stage_anchor(anchor, embedding)
        selection = graph.draft_with_confidence(anchor, position, on_queued=lambda: callbacks.append(True))
        return selection, graph.tree_candidates()

    kernels = {}
    def parity():
        expected = eager_step()
        with audit_kernels(dspark_head, kernels):
            actual = graph_step()
        return (actual == expected and torch.equal(eager._k_ring, graph._k_ring)
                and torch.equal(eager._v_ring, graph._v_ring))

    wrap_exact = parity()
    commit_pos = len(prefix)
    position = commit_pos + len(slots)
    for drafter in (eager, graph):
        drafter.reset()
        drafter.commit_taps(prefix, 0)
    exact = parity() and wrap_exact
    for name in ("commit_step", "draft"):
        for entry in packaged[name]._prepared:
            kernel = getattr(entry, "prepared", entry).compiled_kernel
            kernels[(f"packaged.{name}.{kernel.name}", kernel.hash)] = kernel
    audit = usage(kernels)
    head = graph._dspark_head
    # Use the runtime binding for screen-only timing so its launch options match.
    def record_screen(symbol, loader, grid, arguments, options, **kwargs):
        if symbol.endswith(".screen_head_shortlist_i4"):
            calls.append(partial(launch, symbol, loader, grid, arguments, options, **kwargs))
        return launch(symbol, loader, grid, arguments, options, **kwargs)

    calls = []
    launch = dspark_head.launch_helper_kernel
    with patch.object(dspark_head, "launch_helper_kernel", record_screen):
        head._screen()
    record = {"exact_unmerged": exact, "exact_at_ring_wrap": wrap_exact, "resources": audit,
              "captured_graphs": len(graph._step_graph.graphs), "prefix_tokens": len(prefix) + len(slots)}
    failures = []
    if not exact or len(callbacks) != 2 or len(graph._step_graph.graphs) != 2:
        failures.append("single drafter graph parity, graph count or callback")
    if not all(map(spill_free, audit.values())):
        failures.append("drafter graph contains stack or local memory use")
    if exact:
        record["screen_ms"] = time_twice(calls[0], repeats=100)
        record["graph_gpu_ms"] = []
        for _ in range(2):
            begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            begin.record()
            for _ in range(100):
                graph._step_graph.graphs[True].replay()
            end.record()
            end.synchronize()
            record["graph_gpu_ms"].append(begin.elapsed_time(end) / 100)
        for name, run in (("baseline_wall_ms", eager_step), ("candidate_wall_ms", graph_step)):
            record[name] = []
            for _ in range(2):
                start = perf_counter()
                for _ in range(100):
                    run()
                record[name].append((perf_counter() - start) * 10)
        record["components_gpu_ms"] = {
            "commit_step": time_twice(partial(graph._commit_step_fn, graph._commit_taps, graph._commit_pos), repeats=45),
            "draft": time_twice(partial(graph._draft_fn, graph._block_embeds, graph._positions,
                                       graph._prefix_bounds, graph._k_views, graph._v_views), repeats=45),
            "dspark_head": time_twice(head._walk, repeats=45),
        }
        if max(record["candidate_wall_ms"]) > 1.12:
            failures.append("single drafter graph exceeded 1.12 ms/round")
        if max(record["screen_ms"]) > 0.20:
            failures.append("INT4 shortlist screening exceeded 0.20 ms")
    return record, failures


def prompts():
    result = {}
    for file in ("prompts_dspark.json", "prompts_longctx.json"):
        result.update(json.loads((EXAMPLE / "dspark" / file).read_text()))
    return result


def plain_reference(runtime, state, prompt, *, length=128):
    logits, token = runtime.create_outputs()
    other = torch.empty_like(token)
    runtime.reset_state(state, preserve_graphs=True)
    runtime.prefill_into(logits, token, prompt, state, require_logits=True)
    if not bool(torch.isfinite(logits).all()):
        raise ValueError("Nonfinite plain prefill logits")
    ids = [runtime.read_next_token(token, state)]
    for _ in range(length - 1):
        runtime.run_into(logits, other, token, state, require_logits=False)
        ids.append(runtime.read_next_token(other, state))
        token, other = other, token
    return ids


def check_e2e(args):
    inputs = prompts()
    records, failures = {"workloads": {}, "mean_tok_s": []}, []
    runtime = load(args.target, device=DEVICE, trust_verified=True)
    try:
        records["fp32_tree_attention"] = runtime.supports_fp32_tree_attention
        records["lazy_tree_gdn"] = runtime.supports_lazy_tree_gdn
        state = runtime.create_state()
        plain = {name: plain_reference(runtime, state, inputs[name]) for name in args.workload}
        session = DFlash2SpeculativeSession.load(runtime, args.drafter, max_context=runtime.context_capacity)
        if not session.tree_verify or session._max_width != 10 or session.drafter._step_graph is None:
            raise RuntimeError("Expected g008 tree, width 10 and single-graph drafter")
        for name in args.workload:
            print(f"Warming {name}", flush=True)
            session.reset(state)
            session.warmup(state, inputs[name])
            session.reset(state)
            probe = session.generate(inputs[name], state, gen_len=128)
            if probe["token_ids"] != plain[name]:
                first = next(i for i, (a, b) in enumerate(zip(probe["token_ids"], plain[name], strict=True)) if a != b)
                failures.append(f"{name} greedy parity failed at token {first}")
                print(json.dumps({"workload": name, "first_mismatch": first,
                                  "expected": plain[name][first], "actual": probe["token_ids"][first]}), flush=True)
                continue
            outputs = []
            runs = records["workloads"][name] = []
            for run in range(1, 3):
                session.reset(state)
                cache = []

                def after_prefill():
                    cache.append(_cache_counts(runtime))

                result = session.generate(inputs[name], state, gen_len=128, after_prefill=after_prefill)
                end_cache = _cache_counts(runtime)
                ids = result.pop("token_ids")
                outputs.append(ids)
                matches = sum(a == b for a, b in zip(ids, plain[name], strict=True))
                steps = result["rounds"]
                record = {
                    "run": run, "matches": matches, "tok_s": 127000 / result["decode_ms"],
                    "ms_per_round": result["decode_ms"] / steps, **result,
                }
                if cache[0] is not None and end_cache is not None:
                    record["misses_per_round"] = (end_cache[1] - cache[0][1]) / steps
                runs.append(record)
            deterministic = outputs[0] == outputs[1]
            for record in runs:
                record["det"] = deterministic
                print(json.dumps({"workload": name, **record}), flush=True)
            if not deterministic or any(record["matches"] != 128 for record in runs):
                failures.append(f"{name} greedy parity or repeat determinism")
        if all(name in records["workloads"] for name in SHORT_MEAN):
            records["mean_tok_s"] = [sum(records["workloads"][name][i]["tok_s"] for name in SHORT_MEAN) / 4
                                     for i in range(2)]
            if min(records["mean_tok_s"]) < 285:
                failures.append("short four-workload mean below 285 tok/s")
        if "p8k" in records["workloads"] and min(row["tok_s"] for row in records["workloads"]["p8k"]) < 245:
            failures.append("p8k below 245 tok/s")
        session.reset(state, preserve_graphs=False)
    finally:
        runtime.close()
    return records, failures


def calibrate(args):
    import numpy as np

    sys.path.insert(0, str(EXAMPLE / "benchmark"))
    from collect_expert_profile import EXPERTS, LAYERS, RouteCollector, rank_experts, write_profile

    runtime = load(args.target, device=DEVICE, trust_verified=True)
    inputs = prompts()
    aggregate = np.zeros((LAYERS, EXPERTS), dtype=np.int64)
    records = {}
    try:
        state = runtime.create_state()
        logits, token = runtime.create_outputs()
        other = torch.empty_like(token)
        collector = RouteCollector(torch, runtime, args.target)
        for name, ids in inputs.items():
            runtime.reset_state(state, preserve_graphs=True)
            runtime.prefill_into(logits, token, ids, state, require_logits=False)
            runtime.read_next_token(token, state)
            with collector.hooks():
                for _ in range(args.decode_steps):
                    runtime.run_into(logits, other, token, state, capture_graph=False, require_logits=False)
                    runtime.read_next_token(other, state)
                    token, other = other, token
            counts = collector.take_counts(args.decode_steps)
            aggregate += counts
            records[name] = {"prefill_tokens": len(ids), "decode_steps": args.decode_steps,
                             "expert_selections": int(counts.sum())}
            print(json.dumps({"calibration": name, **records[name]}), flush=True)
    finally:
        runtime.close()
    write_profile(args.profile, rank_experts(aggregate))
    return {"path": str(args.profile), "workloads": records,
            "sha256": hashlib.sha256(args.profile.read_bytes()).hexdigest()}, []


def verify_packaged(path, evidence):
    if evidence is None:
        return verify_artifact(path)
    document = json.loads(evidence.read_text())
    manifest = json.loads((path / "artifact.json").read_text())
    if (document.get("command") != "artifact.verify" or not document.get("ok")
            or document.get("artifact") != manifest or manifest["codegen_backend"] != "triton"
            or any(path.rglob("*.cu"))):
        raise ValueError(f"Invalid Triton artifact verification evidence for {path}")
    return {"artifact": str(path), "evidence": str(evidence), "verified": True}


def environment(args):
    values = _benchmark_environment(896, False)
    values.update({
        "FLAGMEGA_PREFILL_FINAL_CLOCK_ADMIT": "0",
        "FLAGMEGA_DSPARK_TREE_VERIFY": "1",
        "FLAGMEGA_DFLASH2_MAX_VERIFY_WIDTH": "10",
        "FLAGMEGA_DSPARK_DRAFT_VOCAB_SIZE": "65536",
        "FLAGMEGA_DSPARK_DRAFT_VOCAB_PATH": str(args.shortlist),
    })
    if args.profile.is_file():
        values["FLAGMEGA_EXPERT_PROFILE"] = str(args.profile)
    return values


def capture_environment():
    props = torch.cuda.get_device_properties(DEVICE)
    query = subprocess.check_output(
        ["nvidia-smi", "--id=0", "--query-gpu=driver_version,clocks.sm,clocks.mem", "--format=csv,noheader"],
        text=True,
    ).strip()
    driver, sm_clock, mem_clock = query.split(", ")
    return {
        "gpu": props.name, "gpu_uuid": str(props.uuid), "driver": driver, "torch": torch.__version__,
        "clock_sm": sm_clock, "clock_memory": mem_clock, "triton": triton.__version__,
        "flagtree": subprocess.check_output(
            ["git", "-C", str(Path(triton.__file__).resolve().parent), "rev-parse", "HEAD"], text=True,
        ).strip(),
        "flagmega": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
    }


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=Path, default=ARTIFACTS / "minicpm-o55-g007")
    parser.add_argument("--drafter", type=Path, default=ARTIFACTS / "dspark-drafter-nvfp4-g007")
    parser.add_argument("--shortlist", type=Path, default=ASSETS / "draft_vocab_64k_v2.pt")
    parser.add_argument("--profile", type=Path, default=ASSETS / "minicpm_o55-40x256-g008.prof")
    parser.add_argument("--decode-steps", type=int, default=128)
    parser.add_argument("--workload", nargs="+", default=WORKLOADS)
    checks = {"lazy": check_lazy, "head": check_head, "drafter": check_drafter,
              "profile": calibrate, "e2e": check_e2e}
    parser.add_argument("--checks", nargs="+", choices=(*checks, "static"), default=[*checks, "static"])
    parser.add_argument("--output", type=Path)
    parser.add_argument("--head-fixture", type=Path)
    parser.add_argument("--verified-target", type=Path)
    parser.add_argument("--verified-drafter-dir", type=Path)
    args = parser.parse_args()
    torch.manual_seed(8)
    report = {"environment": capture_environment(), "command": [sys.executable, *sys.argv],
              "settings": environment(args), "failures": [], "errors": []}
    if any(name in args.checks for name in ("head", "drafter", "profile", "e2e")):
        report["artifact_verification"] = [verify_packaged(args.target, args.verified_target)]
    if any(name in args.checks for name in ("drafter", "e2e")):
        for role in ("commit", "commit_step", "draft"):
            evidence = None if args.verified_drafter_dir is None else args.verified_drafter_dir / f"verify-{role}.json"
            report["artifact_verification"].append(verify_packaged(args.drafter / role, evidence))
    with patch.dict(os.environ, environment(args)):
        for name in args.checks:
            try:
                if name == "static":
                    report[name], failures = check_static()
                    report["failures"].extend(failures)
                else:
                    report[name], failures = checks[name](args)
                    report["failures"].extend(failures)
                if name == "profile" and args.profile.is_file():
                    os.environ["FLAGMEGA_EXPERT_PROFILE"] = str(args.profile)
                    report["settings"]["FLAGMEGA_EXPERT_PROFILE"] = str(args.profile)
                print(json.dumps({"check": name, "result": report[name]}), flush=True)
            except Exception as exc:
                traceback.print_exc()
                report["errors"].append(f"{name}: {type(exc).__name__}: {exc}")
            finally:
                gc.collect()
                torch.cuda.empty_cache()
                if args.output:
                    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"failures": report["failures"], "errors": report["errors"]}), flush=True)
    return int(bool(report["errors"] or report["failures"]))


if __name__ == "__main__":
    raise SystemExit(main())
