# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Gate batch-one Qwen3-1.7B BF16 decode against the PR base on the same GPU."""

import argparse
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

MODEL_CONFIG = {
    "architectures": ["Qwen3ForCausalLM"],
    "model_type": "qwen3",
    "vocab_size": 151936,
    "num_hidden_layers": 28,
    "hidden_size": 2048,
    "intermediate_size": 6144,
    "num_attention_heads": 16,
    "num_key_value_heads": 8,
    "head_dim": 128,
    "hidden_act": "silu",
    "attention_bias": False,
    "mlp_bias": False,
    "rms_norm_eps": 1e-6,
    "rope_theta": 1000000,
    "max_position_embeddings": 40960,
    "tie_word_embeddings": True,
}
WEIGHT_SEED = 2026
PROFILE = "vllm-493bd8323-inductor-level3"
PROMPT_TOKEN = 9707
CONTEXT = 128
STEPS = 100
SAMPLES_PER_REVISION = 5
SAMPLE_ORDER = ("baseline", "candidate", "candidate", "baseline", "candidate", "baseline", "baseline",
                "candidate", "baseline", "candidate")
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


def generate_checkpoint(root, config):
    import torch
    from safetensors.torch import save_file

    root.mkdir()
    generator = torch.Generator(device="cpu").manual_seed(WEIGHT_SEED)
    weight_map = {}
    hidden = config["hidden_size"]
    intermediate = config["intermediate_size"]
    head_dim = config["head_dim"]
    query_size = config["num_attention_heads"] * head_dim
    kv_size = config["num_key_value_heads"] * head_dim

    def save_shard(filename, shapes):
        weights = {}
        for name, shape in shapes.items():
            mean = 1.0 if name.endswith("norm.weight") else 0.0
            weight = torch.empty(shape, dtype=torch.bfloat16, device="cpu")
            weights[name] = weight.normal_(mean, 0.02, generator=generator)
        save_file(weights, root / filename)
        weight_map.update(dict.fromkeys(weights, filename))

    save_shard("embeddings.safetensors", {
        "model.embed_tokens.weight": (config["vocab_size"], hidden),
        "model.norm.weight": (hidden,),
    })
    layer_shapes = {
        "input_layernorm.weight": (hidden,),
        "self_attn.q_proj.weight": (query_size, hidden),
        "self_attn.k_proj.weight": (kv_size, hidden),
        "self_attn.v_proj.weight": (kv_size, hidden),
        "self_attn.q_norm.weight": (head_dim,),
        "self_attn.k_norm.weight": (head_dim,),
        "self_attn.o_proj.weight": (hidden, query_size),
        "post_attention_layernorm.weight": (hidden,),
        "mlp.gate_proj.weight": (intermediate, hidden),
        "mlp.up_proj.weight": (intermediate, hidden),
        "mlp.down_proj.weight": (hidden, intermediate),
    }
    # Keep only one shard of weights in memory while writing the checkpoint.
    for layer in range(config["num_hidden_layers"]):
        prefix = f"model.layers.{layer}."
        save_shard(f"layer-{layer:02d}.safetensors", {prefix + name: shape for name, shape in layer_shapes.items()})

    (root / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}), encoding="utf-8")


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
    if len(baseline) != SAMPLES_PER_REVISION or len(candidate) != SAMPLES_PER_REVISION:
        raise ValueError(f"The gate requires {SAMPLES_PER_REVISION} samples per revision.")
    if any(not math.isfinite(value) or value <= 0 for value in (*baseline, *candidate)):
        raise ValueError("All latency samples must be finite and positive.")
    baseline_median = statistics.median(baseline)
    candidate_median = statistics.median(candidate)
    return candidate_median / baseline_median - 1, candidate_median > baseline_median * (1 + MAX_SLOWDOWN)


def run_gate(args, work):
    import torch

    target = target_for_device(torch)
    checkpoint = work / "checkpoint"
    print(f"Generating Qwen3-1.7B BF16 weights on CPU with seed {WEIGHT_SEED}.", flush=True)
    generate_checkpoint(checkpoint, MODEL_CONFIG)
    interpreters = {"baseline": args.baseline_python, "candidate": Path(sys.executable)}
    artifacts = {side: build_artifact(python, work / side, checkpoint, target) for side, python in interpreters.items()}
    tokens = {side: run_sample(python, artifacts[side], "check") for side, python in interpreters.items()}
    if tokens["baseline"] != tokens["candidate"]:
        raise RuntimeError("Greedy decode differs from the PR base. Timing was not run.")
    print(f"Numerical gate passed for {len(tokens['baseline'])} tokens.", flush=True)

    samples = {side: [] for side in interpreters}
    for side in SAMPLE_ORDER:
        latency = run_sample(interpreters[side], artifacts[side], "measure")
        samples[side].append(latency)
        print(f"{side} sample {len(samples[side])}: {latency:.6f} ms/token", flush=True)
    slowdown, regressed = compare_latency(samples["baseline"], samples["candidate"])
    gpu_runtime = f"ROCm {torch.version.hip}" if torch.version.hip else f"CUDA {torch.version.cuda}"
    summary = ("### FlagMega Qwen3-1.7B decode performance\n\n"
               f"- GPU: {torch.cuda.get_device_name(0)} (`{target}`), PyTorch {torch.__version__}, {gpu_runtime}\n"
               f"- Checkpoint: generated BF16 weights (seed `{WEIGHT_SEED}`), greedy from token `{PROMPT_TOKEN}`\n"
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
    for field in ("baseline-revision", "candidate-revision", "baseline-flagmega", "candidate-flagmega"):
        parser.add_argument(f"--{field}")
    args = parser.parse_args()
    if args.artifact and args.mode and not args.baseline_python:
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
