# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Gate both executable Pi0.5 artifacts against eight FP32 LIBERO frames."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

from benchmark_sota import summarize_accuracy
from generate_reference import REFERENCE_DIR, SEED, load_observations, require_fp32

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pi0p5"))
from build_suite import sha256, verify_suite, write_json  # noqa: E402
from runtime_pipeline import Pi0p5Pipeline  # noqa: E402


def evaluate(suite_path, observations, reference, *, eager=False):
    suite = verify_suite(suite_path)
    frames = load_observations(observations)
    with np.load(reference, allow_pickle=False) as fixture:
        expected = fixture["robot_actions"]
        noise = fixture["noise"]
        np.testing.assert_array_equal(suite["prompt_ids"], fixture["prompt_ids"])
    require_fp32("reference", expected, (len(frames), 10, 7))
    require_fp32("noise", noise, (10, 32))
    np.testing.assert_array_equal(noise, torch.randn((10, 32), generator=torch.Generator().manual_seed(SEED)).numpy())
    actual = []
    deterministic = True
    overlap_parity = []
    with Pi0p5Pipeline(suite, eager=eager, verified=True) as pipeline:
        for frame in frames:
            first = pipeline.infer(frame, noise=noise)["actions"]
            again = pipeline.infer(frame, noise=noise)["actions"]
            deterministic &= np.array_equal(first.view(np.uint32), again.view(np.uint32))
            actual.append(first)
            if pipeline.overlap and not eager:
                serial = pipeline.infer(frame, noise=noise, overlap=False)["actions"]
                overlap_parity.append(torch.equal(torch.from_numpy(first.view(np.int32)),
                                                  torch.from_numpy(serial.view(np.int32))))
    actual = np.stack(actual)
    finite = bool(np.isfinite(actual).all())
    accuracy = summarize_accuracy(actual, expected) if finite else None
    checks = {"all_finite": finite, "deterministic_repeat": deterministic}
    if overlap_parity:
        checks["serial_overlap_bitwise"] = all(overlap_parity)
    if accuracy is not None:
        mean = accuracy["aggregate"]["mean"]
        median = accuracy["aggregate"]["median"]
        checks.update({
            "mean_cosine_at_least_0_98": mean["cosine"] >= 0.98,
            "median_cosine_at_least_0_995": median["cosine"] >= 0.995,
            "median_relative_l2_at_most_0_05": median["relative_l2"] <= 0.05,
            "mean_mae_at_most_0_035": mean["mae"] <= 0.035,
        })
        for frame in accuracy["per_frame"]:
            print(json.dumps(frame), flush=True)
        print(json.dumps(accuracy["aggregate"], indent=2), flush=True)
    print(json.dumps(checks), flush=True)
    return {
        "numerics": "pass" if all(checks.values()) else "fail",
        "checks": checks,
        "serial_overlap_bitwise_per_frame": overlap_parity,
        "frames": len(frames),
        "seed": SEED,
        "mode": "eager" if eager else "cuda_graph",
        "reference_sha256": sha256(reference),
        "observations_sha256": sha256(observations),
        "artifacts": suite["artifacts"],
        "robot": accuracy,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", type=Path, required=True)
    parser.add_argument("--observations", type=Path, default=REFERENCE_DIR / "pi05_libero.npz")
    parser.add_argument("--reference", type=Path, default=REFERENCE_DIR / "reference_fp32.npz")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--eager", action="store_true")
    args = parser.parse_args()
    report = evaluate(args.suite, args.observations, args.reference, eager=args.eager)
    write_json(args.output, report)
    print(f"Numerics {report['numerics']} ({args.output})", flush=True)
    if report["numerics"] != "pass":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
