#!/usr/bin/env python3
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Build and verify the SM120 DSpark drafter and its two KV commit programs."""

import argparse
from dataclasses import replace
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[4]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rdata-cache-dir", type=Path)
    parser.add_argument("--verify-import-only", action="store_true",
                        help="Verify and retain the imported IR for draft, commit and commit_step.")
    quantization = parser.add_mutually_exclusive_group()
    quantization.add_argument("--quant", choices=("q8_0", "nvfp4", "bf16"))
    quantization.add_argument("--quantize-q8", action=argparse.BooleanOptionalAction, default=None)
    args = parser.parse_args()
    quant = args.quant or ("bf16" if args.quantize_q8 is False else "q8_0")
    sys.path.insert(0, str(ROOT / "src"))
    from flagmega.compiler.models.dflash2 import (
        DFlash2Importer,
        quantize_dflash2_checkpoint_q8_0,
        save_dspark_head_assets,
    )
    from flagmega.ir import emit_module, load_module

    checkpoint = args.checkpoint.resolve(strict=True)
    output = args.output.absolute()
    importer = DFlash2Importer(checkpoint)
    if importer.config.draft_variant != "dspark":
        parser.error("--checkpoint must be a Qwen3DSparkModel")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    env.pop("FLAGMEGA_DFLASH2_PROJECTION_QUANTIZATION", None)
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(ROOT / "src"), env.get("PYTHONPATH"))))

    def run(*arguments):
        command = [sys.executable, "-m", "flagmega", *map(str, arguments), "--json"]
        print(shlex.join(command), flush=True)
        subprocess.run(command, cwd=ROOT, env=env, check=True)

    cache = [] if args.rdata_cache_dir is None else ["--rdata-cache-dir", args.rdata_cache_dir.absolute()]
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".dspark-ir-", dir=output.parent) as directory:
        build_checkpoint = checkpoint
        build_importer = DFlash2Importer(checkpoint, projection_quantization=quant)
        if quant == "nvfp4":
            if not importer._has_key("layers.0.self_attn.q_proj.weight"):
                parser.error("--quant nvfp4 requires the original dense checkpoint.")
            env["FLAGMEGA_DFLASH2_PROJECTION_QUANTIZATION"] = "nvfp4"
        elif quant == "q8_0":
            from safetensors.torch import save_file

            quantized = quantize_dflash2_checkpoint_q8_0(importer.checkpoint)
            checkpoint_parent = output if args.verify_import_only else Path(directory)
            build_checkpoint = checkpoint_parent / "checkpoint"
            build_checkpoint.mkdir(exist_ok=True)
            (build_checkpoint / "config.json").write_text(json.dumps(quantized.config), encoding="utf-8")
            save_file({key: quantized.load_tensor(key).contiguous() for key in sorted(quantized.keys)},
                      build_checkpoint / "model.safetensors")
            build_importer = DFlash2Importer(build_checkpoint, projection_quantization=quant)
        for role, fixed in (("commit", None), ("commit_step", importer.config.block_size), ("draft", None)):
            ir_dir = output if args.verify_import_only else Path(directory)
            imported = ir_dir / f"{role}.py"
            if role == "draft":
                run("import", "--model", build_checkpoint, "--full-model", "--output", imported)
                module = load_module(imported)
            else:
                module = build_importer.import_commit_module(max_tokens=4096, fixed_tokens=fixed)
            if role in ("commit_step", "draft"):
                module = replace(module, metadata={**module.metadata, "kernel_program_kind": "ordinary",
                                                   "nvidia_pdl": True})
            emit_module(module, imported)
            run("verify", imported, "--expect-stage", "imported", "--expect-dialect", "high_level")
            if args.verify_import_only:
                continue
            run("compile", "--input", imported, "--checkpoint", build_checkpoint, "--target", "nvidia-sm120",
                "--topology", "nvidia-rtx5060ti", "--placement", "x=1/b", "--codegen-backend", "triton",
                "--emit-executable", "--bufferize-opt-level", "fast", *cache, "--output", output / role)
            run("artifact", "verify", output / role)
    if not args.verify_import_only:
        print(save_dspark_head_assets(importer, output), flush=True)


if __name__ == "__main__":
    main()
