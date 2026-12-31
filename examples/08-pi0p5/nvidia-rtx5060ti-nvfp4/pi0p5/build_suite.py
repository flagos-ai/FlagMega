# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Build and verify the two pure Triton-TLE Pi0.5 SM120 artifacts."""

import argparse
import hashlib
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

from runtime_pipeline import CACHE_DIR, CHECKPOINT, REFERENCE_DIR, WORK_DIR, Pi0p5Pipeline

sys.path.insert(0, str(WORK_DIR / "benchmark"))
from generate_reference import load_observations, tokenize  # noqa: E402

TARGET = "nvidia-sm120"
ENTRIES = {"pi0p5_prefix": "prefix", "pi0p5_expert": "expert_step"}


def flagmega(*arguments):
    command = [sys.executable, "-m", "flagmega", *map(str, arguments), "--json"]
    print(f"$ {shlex.join(command)}", flush=True)
    run = subprocess.run(command, capture_output=True, text=True)
    print(run.stderr, file=sys.stderr, end="", flush=True)
    if run.returncode:
        print(run.stdout, end="", flush=True)
        raise SystemExit(run.returncode)
    return json.loads(run.stdout)


def sha256(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            result.update(chunk)
    return result.hexdigest()


def write_json(path, body):
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(path.suffix + ".tmp")
    pending.write_text(json.dumps(body, indent=2, allow_nan=False) + "\n")
    pending.replace(path)


def set_cache(cache):
    triton = Path(cache) / "triton"
    triton.mkdir(parents=True, exist_ok=True)
    os.environ["TRITON_CACHE_DIR"] = str(triton)


def verify_artifact(path, entry):
    result = flagmega("artifact", "verify", path)["artifact"]
    if (result["target"], result["codegen_backend"], result["status"], result["entry"]) != (
        TARGET, "triton", "executable", entry
    ):
        raise ValueError(f"{path} disagrees with the executable SM120 Triton suite contract")
    digest = sha256(Path(path) / "artifact.json")
    print(f"Verified {entry} ({digest})", flush=True)
    return {"path": str(path), "sha256": digest}


def verify_suite(root):
    suite = json.loads((root / "suite.json").read_text())
    for name, entry in ENTRIES.items():
        record = suite["artifacts"][name]
        if verify_artifact(record["path"], entry) != record:
            raise ValueError(f"Manifest hash changed for {name}")
    set_cache(suite["cache"])
    return suite


def build(args):
    checkpoint = args.checkpoint.resolve()
    output = args.output.absolute()
    set_cache(args.cache)
    ids = tokenize(checkpoint)
    with np.load(args.reference, allow_pickle=False) as fixture:
        np.testing.assert_array_equal(ids, fixture["prompt_ids"])
        noise = fixture["noise"]
    observed = load_observations(args.observations)
    artifacts = {}
    for name, entry in ENTRIES.items():
        imported = output / "imported" / f"{name}.py"
        artifact = output / name
        if not args.reuse_artifacts:
            imported.parent.mkdir(parents=True, exist_ok=True)
            flagmega("import", "--model", checkpoint, "--full-model", "--entry", entry,
                     "--buckets", len(ids), "--output", imported)
            flagmega("verify", imported, "--expect-stage", "imported", "--expect-dialect", "high_level")
            flagmega("compile", "--input", imported, "--checkpoint", checkpoint, "--target", TARGET,
                     "--codegen-backend", "triton", "--emit-executable", "--rdata-cache-dir", args.cache / "rdata",
                     "--dump-stages", "none", "--output", artifact)
        flagmega("verify", artifact / "ir/final.py", "--expect-stage", "bufferized_tir",
                 "--expect-dialect", "bufferized_tir")
        artifacts[name] = verify_artifact(artifact, entry)
    suite = {
        "checkpoint": str(checkpoint),
        "cache": str(args.cache.absolute()),
        "prompt_ids": ids.tolist(),
        "artifacts": artifacts,
        "profile_inputs": {name: str(output / f"profile_input_{name}.pt") for name in ("prefix", "expert")},
    }
    print("Preparing both verified artifacts for the frame-zero smoke test", flush=True)
    with Pi0p5Pipeline(suite, eager=True, verified=True) as pipeline:
        actions = pipeline.infer(observed[0], noise=noise)["actions"]
        if not np.isfinite(actions).all():
            raise ValueError("Nonfinite frame-zero actions from verified artifacts")
        for path, inputs in zip(suite["profile_inputs"].values(), pipeline.profile_inputs(), strict=True):
            torch.save(inputs, path)
    write_json(output / "suite.json", suite)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--cache", type=Path, default=CACHE_DIR)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--observations", type=Path, default=REFERENCE_DIR / "pi05_libero.npz")
    parser.add_argument("--reference", type=Path, default=REFERENCE_DIR / "reference_fp32.npz")
    parser.add_argument("--reuse-artifacts", action="store_true", help="Verify and profile existing artifacts.")
    build(parser.parse_args())


if __name__ == "__main__":
    main()
