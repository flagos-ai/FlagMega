# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Compile and run Qwen3-1.7B BF16 on MetaX C550 (standalone FlagMega).

Uses the standalone ``flagmega`` package (never ``triton.flagmega``).
The strict ordinary-fast recipe runs with either caller-side Graph replay
or prebound, noncapturing ordinary launches.
"""

from __future__ import annotations

import argparse
import collections
from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path
import statistics
import time

from flagmega import Compiler, CompileOptions, ir
from flagmega.artifacts import write_artifact
from flagmega.codegen.triton.tir_package import describe_tir_package
from flagmega.importer import (
    DirectoryCheckpoint,
    VLLM_INDUCTOR_LEVEL3,
    apply_numerical_profile,
    import_qwen3_model,
)
from flagmega.selection import SelectionPlan, load_plan, override_plan
from flagmega.targets.metax import MetaxC550Options

_KV_BLOCK_SIZE = 256
_DEFAULT_KV_BLOCKS = 16
_DEFAULT_PROMPT = (785, 6722, 315, 9625, 374)


def _parse_placement(text: str | None) -> ir.Placement | None:
    if not text:
        return None
    parts = [p.strip() for p in text.lower().split("x") if p.strip()]
    if len(parts) != 2:
        raise SystemExit(f"--placement must look like 4x8 or 16x16, got {text!r}")
    return ir.Placement((int(parts[0]), int(parts[1])), "yx", "bb")


def _parse_prompt(text: str) -> list[int]:
    tokens = [int(x.strip()) for x in text.split(",") if x.strip()]
    if not tokens:
        raise SystemExit("--prompt-ids requires at least one token id")
    return tokens


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _parse_override_pairs(raw: object) -> list[tuple[str, str]]:
    if isinstance(raw, dict):
        if "choices" in raw and isinstance(raw["choices"], list):
            raw = raw["choices"]
        else:
            pairs = []
            for k, v in raw.items():
                if not isinstance(k, str) or not isinstance(v, str):
                    raise ValueError("JSON distribution plan mapping must have string point_id -> candidate_id.")
                pairs.append((k, v))
            return pairs
    if isinstance(raw, list):
        pairs = []
        for item in raw:
            if not (isinstance(item, (list, tuple)) and len(item) == 2 and all(isinstance(x, str) for x in item)):
                raise ValueError("JSON distribution plan list must contain [point_id, candidate_id] string pairs.")
            pairs.append((item[0], item[1]))
        return pairs
    raise ValueError("JSON distribution plan must be a mapping or list of [point_id, candidate_id] pairs.")


def _load_distribution_plan(path: Path, proposed_module: ir.IRModule) -> SelectionPlan:
    """Load an external distribution plan and verify semantic hash & candidates."""
    if path.suffix == ".py":
        plan = load_plan(path)
        if plan.input_semantic_hash != proposed_module.semantic_hash:
            raise ValueError(
                f"SelectionPlan hash mismatch: plan={plan.input_semantic_hash}, proposed={proposed_module.semantic_hash}"
            )
    else:
        raw = json.loads(path.read_text(encoding="utf-8"))
        pairs = _parse_override_pairs(raw)
        if not pairs:
            raise ValueError(f"Distribution plan {path} contains no selection overrides.")
        plan = override_plan(proposed_module, pairs, rationale=f"Explicit external plan from {path.name}")

    # Validate every point_id and candidate_id against the real proposed choices.
    point_map = {pt.id: pt for pt in proposed_module.selection_points}
    for rec in plan.records:
        pt = point_map.get(rec.point_id)
        if pt is None:
            raise ValueError(f"Unknown selection point_id {rec.point_id!r} in {path}")
        valid_ids = {c.id for c in pt.candidates}
        if rec.candidate_id not in valid_ids:
            raise ValueError(
                f"Candidate {rec.candidate_id!r} is not valid for point {rec.point_id!r}; "
                f"valid: {sorted(valid_ids)}"
            )
    return plan


def compile_module(
    imported: ir.IRModule,
    options: CompileOptions,
    *,
    distribution_plan_path: Path | None = None,
) -> ir.IRModule:
    """Compile an imported module using public FlagMega stages."""
    compiler = Compiler(options)
    if distribution_plan_path is None:
        compiled = compiler.compile(imported).module
    else:
        proposed = compiler.compile(imported, stop_after="propose-distribution").module
        plan = _load_distribution_plan(distribution_plan_path, proposed)
        distributed = compiler.run_stage(proposed, "auto-distributed", plan=plan).module
        compiled = compiler.compile(distributed).module
    if compiled.stage != "bufferized_tir":
        raise RuntimeError(f"expected bufferized_tir, got {compiled.stage!r}")
    return compiled


def _summarize_package(module: ir.IRModule) -> dict[str, object]:
    desc = describe_tir_package(module, specialize_readonly_layout=True)
    kernels = desc["kernels"]
    grids = {
        str(k): v
        for k, v in collections.Counter(tuple(spec["grid"]) for spec in kernels).items()
    }
    coop_count = sum(bool(spec.get("requires_grid_wide_sync")) for spec in kernels)
    region_plan = desc.get("metax_no_graph_regions")
    host_region_count = len(region_plan["regions"]) if isinstance(region_plan, dict) and "regions" in region_plan else 0
    no_graph_enabled = bool(module.metadata.get("metax_no_graph_regions", False))
    if no_graph_enabled and host_region_count < 1:
        raise RuntimeError("metax_no_graph_regions was requested but no verified host region plan was emitted.")
    return {
        "execution_path": "ordinary-no-graph-regions" if no_graph_enabled else "ordinary-host-plan",
        "host_regions": host_region_count,
        "physical_launches": len(kernels),
        "specs": len(kernels),
        "unique_symbols": len({spec["entry_symbol"] for spec in kernels}),
        "grids": grids,
        "cooperative_specs": coop_count,
        "floating_point_contract": module.metadata.get("floating_point_contract"),
        "numerical_contract": module.metadata.get("numerical_contract"),
        "semantic_hash": module.semantic_hash,
    }


def _run_device(
    artifact_dir: Path,
    *,
    device: str,
    prompt_ids: list[int],
    decode_steps: int,
    mode: str,
    timing_trials: int,
    num_blocks: int,
) -> dict[str, object]:
    import torch
    from flagmega.runtime import load as load_runtime

    if mode not in ('graph', 'prebound'):
        raise ValueError("Expected graph or prebound launch mode.")
    prebound_replay = mode == 'prebound'
    runtime = load_runtime(artifact_dir, device=device)
    try:
        if (runtime._metax_no_graph_regions is not None) != prebound_replay:
            raise RuntimeError("Launch mode does not match the artifact's verified C550 host plan.")
        state = runtime.create_state()
        logits, next_token = runtime.create_outputs()
        input_ids = torch.tensor([prompt_ids[0]], dtype=torch.int32, device=device)
        stream = torch.cuda.Stream(device=device)
        # No-Graph region path binds the current non-capturing stream via stream=None.
        run_stream = None if prebound_replay else stream.cuda_stream
        bound_replay = None

        def init_state() -> None:
            runtime._pool_values["workspace"].zero_()
            state.kv_caches.zero_()
            state.seq_lens.zero_()
            state.slot_mapping.fill_(-1)
            state.query_start_loc.copy_(torch.tensor([0, 1], dtype=torch.int32, device=device))
            state.block_table.copy_(
                torch.arange(num_blocks, dtype=torch.int32, device=device).reshape(1, num_blocks)
            )
            input_ids.fill_(prompt_ids[0])

        def invoke_once() -> None:
            if bound_replay is not None:
                bound_replay()
            else:
                runtime.run_into(logits, next_token, input_ids, state, stream=run_stream)

        def prefill() -> None:
            init_state()
            for tok in prompt_ids:
                input_ids.fill_(tok)
                invoke_once()
            stream.synchronize()

        def decode_step() -> None:
            input_ids.copy_(next_token.reshape(input_ids.shape).to(input_ids.dtype))
            invoke_once()

        def logits_sha() -> str:
            return _sha256_bytes(logits.cpu().contiguous().view(torch.uint8).numpy().tobytes())

        def kv_sha() -> str:
            return _sha256_bytes(
                memoryview(state.kv_caches.cpu().contiguous().view(torch.uint8).numpy()).tobytes()
            )

        with torch.cuda.stream(stream):
            init_state()
            stream.synchronize()
            runtime.prepare(input_ids, state, logits=logits, next_token=next_token)
            if prebound_replay:
                # Bind exactly once on the current non-default stream; keep same root references.
                bound_replay = runtime.bind_metax_replay(logits, next_token, input_ids, state)

            # 1. Ordinary eager / no-Graph-region / prebound-replay decode (real 4B Python token delivery)
            prefill()
            eager_tokens = [int(next_token.item())]
            eager_logits_shas = [logits_sha()]
            eager_finite = bool(torch.isfinite(logits).all().item())
            for _ in range(decode_steps):
                decode_step()
                stream.synchronize()
                eager_tokens.append(int(next_token.item()))
                eager_logits_shas.append(logits_sha())
                eager_finite = eager_finite and bool(torch.isfinite(logits).all().item())
            eager_terminal = {
                "seq_len": int(state.seq_lens.item()),
                "slot": int(state.slot_mapping.item()),
                "kv_sha256": kv_sha(),
            }
            if not eager_finite:
                raise RuntimeError("Non-finite logits observed during decode.")
            run_key = "prebound_typed_ordinary" if prebound_replay else "eager"
            run_rec: dict[str, object] = {
                "tokens": eager_tokens,
                "logits_finite": eager_finite,
                "terminal": eager_terminal,
            }
            if prebound_replay:
                run_rec["prebound_typed_ordinary"] = True
            if prebound_replay and timing_trials > 0:
                if decode_steps < 1:
                    raise RuntimeError("--timing-trials requires --decode-steps >= 1.")
                # 1 warmup + timing_trials measured runs; excludes reset/prefill/logits snapshots.
                trials_ms: list[float] = []
                for trial in range(timing_trials + 1):
                    prefill()
                    delivered = [int(next_token.item())]
                    t0 = time.perf_counter_ns()
                    for _ in range(decode_steps):
                        decode_step()
                        stream.synchronize()
                        delivered.append(int(next_token.item()))
                    dt_ms = (time.perf_counter_ns() - t0) / (decode_steps * 1e6)
                    if (
                        delivered != eager_tokens
                        or int(state.seq_lens.item()) != eager_terminal["seq_len"]
                        or int(state.slot_mapping.item()) != eager_terminal["slot"]
                    ):
                        raise RuntimeError(
                            f"No-Graph timing trial {trial} diverged from verified trajectory/terminal state."
                        )
                    if trial > 0:
                        trials_ms.append(dt_ms)
                med_ms = statistics.median(trials_ms)
                run_rec["median_ms_per_token"] = med_ms
                run_rec["tok_per_s"] = 1000.0 / med_ms
                run_rec["trials_ms_per_token"] = trials_ms
            result: dict[str, object] = {run_key: run_rec}

            # 2. Optional caller-side Graph capture & replay (ordinary kernels only)
            if not prebound_replay:
                prefill()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    decode_step()
                stream.synchronize()

                prefill()
                graph_tokens = [int(next_token.item())]
                graph_logits_shas = [logits_sha()]
                for _ in range(decode_steps):
                    graph.replay()
                    stream.synchronize()
                    graph_tokens.append(int(next_token.item()))
                    graph_logits_shas.append(logits_sha())
                graph_terminal = {
                    "seq_len": int(state.seq_lens.item()),
                    "slot": int(state.slot_mapping.item()),
                    "kv_sha256": kv_sha(),
                }
                eager_graph_match = (
                    graph_tokens == eager_tokens
                    and graph_logits_shas == eager_logits_shas
                    and graph_terminal == eager_terminal
                )
                if not eager_graph_match:
                    raise RuntimeError("Caller-side Graph replay diverged from ordinary eager decode.")
                graph_rec: dict[str, object] = {
                    "tokens": graph_tokens,
                    "terminal": graph_terminal,
                    "matches_eager": eager_graph_match,
                }
                if timing_trials > 0:
                    if decode_steps < 1:
                        raise RuntimeError("--timing-trials requires --decode-steps >= 1.")
                    # 1 warmup + timing_trials measured runs; first-to-last Python token delivery / decode_steps
                    trials_ms: list[float] = []
                    for trial in range(timing_trials + 1):
                        prefill()
                        delivered = [int(next_token.item())]
                        t0 = time.perf_counter_ns()
                        for _ in range(decode_steps):
                            graph.replay()
                            stream.synchronize()
                            delivered.append(int(next_token.item()))
                        dt_ms = (time.perf_counter_ns() - t0) / (decode_steps * 1e6)
                        if delivered != eager_tokens or int(state.seq_lens.item()) != eager_terminal["seq_len"]:
                            raise RuntimeError(f"Timing trial {trial} diverged from verified eager trajectory/terminal state.")
                        if trial > 0:
                            trials_ms.append(dt_ms)
                    med_ms = statistics.median(trials_ms)
                    graph_rec["median_ms_per_token"] = med_ms
                    graph_rec["tok_per_s"] = 1000.0 / med_ms
                    graph_rec["trials_ms_per_token"] = trials_ms
                graph.reset()
                stream.synchronize()
                result["caller_graph"] = graph_rec
        return result
    finally:
        runtime.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="Local Qwen3-1.7B HF checkpoint directory")
    parser.add_argument("--work-dir", type=Path, required=True, help="Output directory for compiled artifact and summary")
    parser.add_argument("--device", default="cuda:0", help="PyTorch MACA device string (default: cuda:0)")
    parser.add_argument("--placement", default="16x16", help="Explicit block mesh (default: 16x16)")
    parser.add_argument("--preset", choices=("ordinary-fast",), required=True,
                        help="Use the strict ordinary fast recipe")
    parser.add_argument("--launch-mode", choices=("graph", "prebound"), default="graph",
                        help="Use caller-side MACA Graph replay (default) or ordinary prebound no-Graph replay")
    parser.add_argument("--distribution-plan", type=Path,
                        default=Path(__file__).with_name("distribution-16x16.json"),
                        help="Distribution plan to replay (default: the example 16x16 plan)")
    parser.add_argument("--compile-only", action="store_true", help="Emit executable artifact on CPU and skip GPU decode")
    parser.add_argument("--prompt-ids", default=",".join(str(x) for x in _DEFAULT_PROMPT), help="Comma-separated prompt token ids")
    parser.add_argument("--decode-steps", type=int, default=8, help="Number of greedy decode steps after prefill (e.g. 63)")
    parser.add_argument("--timing-trials", type=int, default=0, help="Optional timing trials (0 disables timing)")
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.decode_steps < 0:
        raise SystemExit("--decode-steps must be >= 0")
    if args.timing_trials < 0:
        raise SystemExit("--timing-trials must be >= 0")
    if args.timing_trials > 0 and args.decode_steps < 1:
        raise SystemExit("--timing-trials requires --decode-steps >= 1")

    prompt_ids = _parse_prompt(args.prompt_ids)
    total_tokens = len(prompt_ids) + args.decode_steps + 1
    num_blocks = max(_DEFAULT_KV_BLOCKS, math.ceil(total_tokens / _KV_BLOCK_SIZE))

    checkpoint = DirectoryCheckpoint(args.checkpoint)
    module = import_qwen3_model(checkpoint, block_size=_KV_BLOCK_SIZE, num_blocks=num_blocks)
    module = apply_numerical_profile(module, VLLM_INDUCTOR_LEVEL3)
    module = replace(module, metadata={**module.metadata, "floating_point_contract": "strict"})
    options = CompileOptions(target="metax-c550", codegen_backend="triton", placement=_parse_placement(args.placement),
                             target_options=MetaxC550Options(args.preset, args.launch_mode))
    compiled = compile_module(module, options, distribution_plan_path=args.distribution_plan)

    args.work_dir.mkdir(parents=True, exist_ok=True)
    artifact_dir = write_artifact(
        compiled,
        args.work_dir / "artifact",
        target="metax-c550",
        checkpoint=checkpoint,
        emit_executable=True,
        rdata_cache_dir=args.work_dir / "rdata-cache",
    )

    summary: dict[str, object] = {
        "target": "metax-c550",
        "artifact": str(artifact_dir),
        "compile": _summarize_package(compiled),
        "preset": args.preset,
        "launch_mode": args.launch_mode,
    }

    if not args.compile_only:
        if summary["compile"]["cooperative_specs"]:
            raise SystemExit("The C550 example requires ordinary (non-cooperative) specs.")
        summary["device_run"] = _run_device(
            artifact_dir,
            device=args.device,
            prompt_ids=prompt_ids,
            decode_steps=args.decode_steps,
            mode=args.launch_mode,
            timing_trials=args.timing_trials,
            num_blocks=num_blocks,
        )

    out_path = args.work_dir / "summary.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
