#!/usr/bin/env python3
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Build and verify the MiniCPM-o 5.5 text artifact for NVIDIA SM120."""

import argparse
import os
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rdata-cache-dir", type=Path, required=True)
    parser.add_argument("--expert-profile", type=Path)
    parser.add_argument("--reuse-expert-bank-from", type=Path,
                        help="Reuse expert slots from a verified artifact of this checkpoint.")
    parser.add_argument(
        "--weight-budget-mib", type=int, default=14500,
        help="Target weights and expert staging in MiB.",
    )
    parser.add_argument("--dynamic-expert-slots", type=int, default=64)
    args = parser.parse_args()
    if args.weight_budget_mib <= 0 or not 0 <= args.dynamic_expert_slots <= 256:
        parser.error("Specify a positive weight budget and 0–256 dynamic expert slots.")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(ROOT / "src"), env.get("PYTHONPATH"))))

    def run(*arguments):
        command = [sys.executable, "-m", "flagmega", *map(str, arguments), "--json"]
        print(shlex.join(command), flush=True)
        subprocess.run(command, cwd=ROOT, env=env, check=True)

    profile = [] if args.expert_profile is None else ["--expert-profile", args.expert_profile.resolve(strict=True)]
    if args.reuse_expert_bank_from is not None:
        source = args.reuse_expert_bank_from.resolve(strict=True)
        if source == args.output.resolve():
            parser.error("--reuse-expert-bank-from requires a separate output path.")
        run("artifact", "verify", source)
        env["FLAGMEGA_REUSE_EXPERT_BANK_FROM"] = str(source)
    run("compile", "--model", args.checkpoint.resolve(strict=True), "--full-model", "--target", "nvidia-sm120",
        "--topology", "nvidia-rtx5060ti", "--placement", "x=1/b", "--codegen-backend", "triton",
        "--offload", "auto", "--weight-budget-mib", args.weight_budget_mib,
        "--dynamic-expert-slots", args.dynamic_expert_slots, *profile,
        "--emit-executable", "--bufferize-opt-level", "fast", "--rdata-cache-dir", args.rdata_cache_dir.absolute(),
        "--output", args.output.absolute())
    run("artifact", "verify", args.output.absolute())


if __name__ == "__main__":
    main()
