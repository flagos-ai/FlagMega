# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Collect exact MiniCPM-o 5.5 top-k router counts and emit a binary v1 profile."""

import argparse
import json
import os
import re
import struct
import subprocess
from contextlib import ExitStack, contextmanager
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

LAYERS = 40
EXPERTS = 256
TOP_K = 8
BUDGETS = (87, 151, 180, 200, 220)
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
PROMPTS = HERE.parent / "dspark"


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n")
    temporary.replace(path)


def command(*argv):
    return subprocess.check_output(argv, text=True).strip()


def run_metadata(torch, artifact, manifest):
    import triton

    props = torch.cuda.get_device_properties("cuda:0")
    triton_path = Path(triton.__file__).resolve()
    return {
        "artifact": str(artifact),
        "artifact_manifest_sha256": sha256((artifact / "artifact.json").read_bytes()).hexdigest(),
        "artifact_verified": True,
        "target": manifest["target"],
        "bucket_stages": {bucket["id"]: bucket["stage"] for bucket in manifest["buckets"]},
        "flagmega_revision": command("git", "-C", str(REPO), "rev-parse", "HEAD"),
        "flagmega_worktree_status": command("git", "-C", str(REPO), "status", "--short").splitlines(),
        "flagtree_revision": command("git", "-C", str(triton_path.parent), "rev-parse", "HEAD"),
        "flagtree_build": "Triton imported from the local FlagTree Python source tree",
        "triton_path": str(triton_path),
        "triton_cache_dir": os.environ["TRITON_CACHE_DIR"],
        "pytorch": torch.__version__,
        "pytorch_cuda": torch.version.cuda,
        "gpu": props.name,
        "gpu_uuid": str(props.uuid),
        "gpu_total_bytes": props.total_memory,
        "driver": command("nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"),
        "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
    }


def verify_artifact(artifact, evidence):
    import sys

    if evidence is None:
        argv = [sys.executable, "-m", "flagmega", "artifact", "verify", str(artifact), "--json"]
        document = json.loads(subprocess.check_output(argv))
    else:
        document = read_json(evidence)
    if document.get("command") != "artifact.verify" or not document.get("ok"):
        raise RuntimeError("Artifact verification did not pass.")
    manifest = read_json(artifact / "artifact.json")
    if document["artifact"] != manifest:
        raise RuntimeError("Verification evidence belongs to a different artifact manifest.")
    return manifest


def calibration_prompts(tokenizer_path, corpus_path):
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(tokenizer_path / "tokenizer.json"))
    prompts = {
        name: (ids, "short_workloads", str(PROMPTS / "prompts_dspark.json"))
        for name, ids in read_json(PROMPTS / "prompts_dspark.json").items()
    }
    for name, document in read_json(corpus_path).items():
        if "paths" in document:
            chunks = [(REPO / path).read_text() for path in document["paths"]]
            source = document["paths"]
        else:
            chunks = document["texts"]
            source = str(corpus_path)
        ids = []
        for chunk in chunks:
            excerpt = tokenizer.encode(chunk, add_special_tokens=False).ids[:document["tokens_per_excerpt"]]
            ids.extend(excerpt)
        prompts[name] = (ids, document["category"], source)
    long = read_json(PROMPTS / "prompts_longctx.json")["p16k"]
    prompts["long_context_segment"] = (long[4096:9216], "long_context", str(PROMPTS / "prompts_longctx.json"))
    return prompts


def router_layout(artifact, codegen):
    """Read the router's generated frame and integer-ID store offsets."""
    sources = {entry["symbol"]: entry["source"] for entry in codegen["program_sources"]}
    layouts = {}
    for index, spec in enumerate(codegen["kernels"]):
        if spec["calls"] != ["moe_router"]:
            continue
        source = (artifact / sources[spec["entry_symbol"]]).read_text()
        frame_match = re.search(
            r"_flagmega_moe_call_\d+_moe_router\(.*?\+ _flagmega_call_offsets \+ (\d+)\)", source,
        )
        store_match = re.search(
            r"tl.store\(\(workspace.to\(tl.pointer_type\(tl.int32\)\) \+ (\d+)"
            r"(?: \+ tl.cast\(dim_tokens, tl.int64\) \* (\d+))?\) .*?, _fm_selected\)", source,
        )
        if frame_match is None or store_match is None:
            raise RuntimeError(f"Unsupported router workspace layout in {sources[spec['entry_symbol']]}.")
        layer = int(spec["call_path"][0].removeprefix("layer_").removesuffix("_output"))
        frame_index = spec["argument_bindings"][-1]["value"] + int(frame_match[1])
        table, = codegen["function_offset_tables"]
        frame = table["values"][frame_index]
        strides = table.get("linear_strides")
        frame_stride = 0 if strides is None else strides[frame_index]
        layouts[index] = (layer, frame + 4 * int(store_match[1]), frame_stride + 4 * int(store_match[2] or 0))
    if sorted(layer for layer, _, _ in layouts.values()) != list(range(LAYERS)):
        raise RuntimeError("Expected exactly one router launch per layer.")
    return layouts


class RouteCollector:
    """Snapshot router IDs on the bank stream before later kernels reuse workspace."""

    def __init__(self, torch, runtime, artifact):
        self.torch = torch
        self.snapshots = torch.empty(
            (LAYERS, runtime.max_prefill_tokens * TOP_K), device=runtime.device, dtype=torch.int32,
        )
        self.buckets = {
            name: (bucket, router_layout(artifact, bucket.codegen))
            for name in runtime.bucket_ids
            if (bucket := runtime.bucket_runtime(name)) is not None
        }
        self.windows = []
        self.layers = set()

    @contextmanager
    def hooks(self):
        with ExitStack() as stack:
            stack.enter_context(patch.dict(os.environ, {"FLAGMEGA_DISABLE_CUDA_GRAPH": "1"}))
            for bucket, layouts in self.buckets.values():
                stack.enter_context(patch.object(bucket, "_launch_prepared", self.instrument(bucket, layouts)))
            yield self

    def instrument(self, bucket, layouts):
        launch = bucket._launch_prepared

        def collect(*args, runtime_dims=None, **kwargs):
            tokens = runtime_dims["tokens"]
            original = bucket._prepared
            workspace = bucket._pool_values["workspace"]
            with ExitStack() as stack:
                for index, layout in layouts.items():
                    entry = original[index]
                    hook = self.snapshot_after(entry.launch, layout, workspace, tokens)
                    stack.enter_context(patch.object(entry, "launch", hook))
                launch(*args, runtime_dims=runtime_dims, **kwargs)
            if self.layers != set(range(LAYERS)):
                raise RuntimeError(f"Expected 40 router snapshots, got {sorted(self.layers)}.")
            self.windows.append(self.snapshots[:, :tokens * TOP_K].cpu().numpy())
            self.layers.clear()

        return collect

    def snapshot_after(self, launch, layout, workspace, tokens):
        layer, offset, stride = layout
        start = offset + stride * tokens

        def snapshot(*args, stream=None, **kwargs):
            launch(*args, stream=stream, **kwargs)
            if layer in self.layers:
                raise RuntimeError(f"Duplicate router launch for layer {layer}.")
            self.layers.add(layer)
            values = workspace.narrow(0, start, 4 * tokens * TOP_K).view(self.torch.int32)
            active = self.torch.cuda.current_stream(workspace.device)
            if stream is not None and stream != active.cuda_stream:
                with self.torch.cuda.stream(self.torch.cuda.ExternalStream(stream, device=workspace.device)):
                    self.snapshots[layer, :tokens * TOP_K].copy_(values)
                    active.wait_stream(self.torch.cuda.current_stream(workspace.device))
            else:
                self.snapshots[layer, :tokens * TOP_K].copy_(values)

        return snapshot

    def take_counts(self, expected_tokens):
        import numpy as np

        ids = np.concatenate(self.windows, axis=1)
        self.windows.clear()
        expected = (LAYERS, expected_tokens * TOP_K)
        if ids.shape != expected or ids.min() < 0 or ids.max() >= EXPERTS:
            raise RuntimeError(f"Invalid router IDs with dimensions {ids.shape}, expected {expected}.")
        per_token = np.sort(ids.reshape(LAYERS, expected_tokens, TOP_K), axis=-1)
        if (np.diff(per_token, axis=-1) == 0).any():
            raise RuntimeError("Repeated expert within a top-k router row.")
        return np.stack([np.bincount(row, minlength=EXPERTS) for row in ids])


def check_logits(torch, logits, next_token, token_id):
    if not torch.isfinite(logits).all().item() or int(logits.argmax().item()) != token_id:
        raise RuntimeError("Logits are nonfinite or greedy token differs from logits argmax.")
    if not 0 <= token_id < logits.numel() or int(next_token.item()) != token_id:
        raise RuntimeError("Unexpected next-token value.")


def collect_prompt(torch, runtime, state, outputs, collector, ids, decode_steps):
    logits, token, destination = outputs
    runtime.reset_state(state, preserve_graphs=True)
    runtime.prefill_into(logits, token, ids, state)
    check_logits(torch, logits, token, runtime.read_next_token(token, state))
    prefill = collector.take_counts(len(ids))
    for _ in range(decode_steps):
        runtime.run_into(logits, destination, token, state, capture_graph=False)
        check_logits(torch, logits, destination, runtime.read_next_token(destination, state))
        token, destination = destination, token
    decode = collector.take_counts(decode_steps)
    if state.length != len(ids) + decode_steps:
        raise RuntimeError("Unexpected committed sequence length.")
    return prefill, decode


def rank_experts(counts):
    return sorted(
        ((layer, expert) for layer in range(LAYERS) for expert in range(EXPERTS)),
        key=lambda pair: (-int(counts[pair]), pair),
    )


def write_profile(path, ranked):
    from flagmega.compiler.models.qwen4_moe.modelopt import ranked_resident_experts

    slots = LAYERS * EXPERTS
    inverse = [0] * slots
    for rank, (layer, expert) in enumerate(ranked):
        inverse[layer * EXPERTS + expert] = rank
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as output:
        output.write(struct.pack("<5I", 1, LAYERS, EXPERTS, slots, slots))
        output.write(b"".join(struct.pack("<HH", *pair) for pair in ranked))
        output.write(struct.pack(f"<{slots}I", *inverse))
    resident = ranked_resident_experts(temporary, LAYERS, EXPERTS, 8000)
    loaded = {(layer, expert) for layer, row in enumerate(resident) for expert in row}
    if loaded != set(ranked[:8000]):
        raise RuntimeError("Expert profile round trip selected different pairs.")
    temporary.replace(path)


def coverage(counts, ranked):
    total = int(counts.sum())
    by_layer = [[] for _ in range(LAYERS)]
    for layer, expert in ranked:
        by_layer[layer].append(expert)

    def result(hits):
        return {"hits": int(hits), "hit_pct": 100 * int(hits) / total}

    return [
        {
            "experts_per_layer": budget,
            "resident_pct": 100 * budget / EXPERTS,
            "arbitrary_id_order": result(counts[:, :budget].sum()),
            "frequency_ranked_per_layer": result(
                sum(int(counts[layer, experts[:budget]].sum()) for layer, experts in enumerate(by_layer)),
            ),
            "frequency_ranked_global_equal_total": result(
                sum(int(counts[pair]) for pair in ranked[:budget * LAYERS]),
            ),
        }
        for budget in BUDGETS
    ]


def main():
    import numpy as np
    import torch

    from flagmega.runtime import load

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, default=HERE / "expert_calibration.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--verify-evidence", type=Path)
    parser.add_argument("--decode-steps", type=int, default=8)
    args = parser.parse_args()
    if args.decode_steps < 1:
        parser.error("--decode-steps must be positive")
    manifest = verify_artifact(args.artifact, args.verify_evidence)
    prompts = calibration_prompts(args.tokenizer, args.corpus)
    prefill_tokens = sum(len(ids) for ids, _, _ in prompts.values())
    if not 16384 <= prefill_tokens <= 32768:
        raise RuntimeError(f"Expected 16K–32K calibration prompt tokens, got {prefill_tokens}.")
    print(f"Loading {args.artifact} for {prefill_tokens} prompt tokens.", flush=True)
    aggregate = np.zeros((2, LAYERS, EXPERTS), dtype=np.int64)
    workloads = []
    with torch.inference_mode():
        runtime = load(args.artifact, device="cuda:0", trust_verified=True)
        try:
            collector = RouteCollector(torch, runtime, args.artifact)
            state = runtime.create_state()
            logits, token = runtime.create_outputs()
            outputs = (logits, token, torch.empty_like(token))
            with collector.hooks():
                for name, (ids, category, source) in prompts.items():
                    counts = collect_prompt(torch, runtime, state, outputs, collector, ids, args.decode_steps)
                    aggregate += np.stack(counts)
                    workloads.append({
                        "name": name,
                        "category": category,
                        "source": source,
                        "prompt_tokens": len(ids),
                        "decode_steps": args.decode_steps,
                        "token_ids_sha256": sha256(struct.pack(f"<{len(ids)}I", *ids)).hexdigest(),
                        "prefill_hits": int(counts[0].sum()),
                        "decode_hits": int(counts[1].sum()),
                    })
                    print(f"{name}: {len(ids)} prefill tokens, {args.decode_steps} decode steps", flush=True)
        finally:
            runtime.close()
    total_counts = aggregate.sum(axis=0)
    ranked = rank_experts(total_counts)
    write_profile(args.output, ranked)
    write_json(args.report, {
        "schema": "flagmega.example.expert-frequency/v1",
        "metadata": run_metadata(torch, args.artifact, manifest),
        "numerics": "pass",
        "workloads": workloads,
        "prefill_tokens": prefill_tokens,
        "decode_steps": len(workloads) * args.decode_steps,
        "routed_hits": int(total_counts.sum()),
        "prefill_counts": aggregate[0].tolist(),
        "decode_counts": aggregate[1].tolist(),
        "coverage": coverage(total_counts, ranked),
        "coverage_prefill": coverage(aggregate[0], ranked),
        "coverage_decode": coverage(aggregate[1], ranked),
        "profile": str(args.output),
        "profile_sha256": sha256(args.output.read_bytes()).hexdigest(),
        "verified_loader_slots": 8000,
    })


if __name__ == "__main__":
    main()
