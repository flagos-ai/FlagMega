# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Stable human/agent command-line interface for FlagMega."""

from __future__ import annotations

import argparse
from pathlib import Path

from flagmega.compiler.core.codegen.host_policy import CPU_EXECUTION_POLICY, CPU_WORKER_EXECUTION_POLICY
from flagmega.compiler.core.stages import stage_names
from flagmega.compiler.targets import target_names
from flagmega.hosting.commands.options import (
    _bucket_options,
    _codegen_option,
    _compiler_options,
    _import_options,
    _json_option,
    _stage_evidence_option,
)
from flagmega.optimize import cli as _optimize_cli
from flagmega.query.command import add_query_subparser
from flagmega.weight_quantization import WEIGHT_QUANTIZATIONS


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="flagmega", description="Editable staged compiler for FlagTree")
    subparsers = parser.add_subparsers(dest="command", required=True)

    verify = subparsers.add_parser("verify", help="Load and verify a Python IR checkpoint")
    verify.add_argument("input")
    verify.add_argument("--expect-stage")
    verify.add_argument("--expect-dialect")
    _json_option(verify)

    inspect = subparsers.add_parser("inspect", help="Inspect a Python IR checkpoint")
    inspect.add_argument("input")
    _json_option(inspect)

    schedule = subparsers.add_parser(
        "schedule",
        help="Inspect the physical call schedule of bufferized Python IR",
    )
    schedule.add_argument("input")
    schedule.add_argument("--function")
    _json_option(schedule)

    diff = subparsers.add_parser("diff", help="Compare two Python IR checkpoints")
    diff.add_argument("lhs")
    diff.add_argument("rhs")
    _json_option(diff)

    candidates = subparsers.add_parser("candidates", help="List compiler selection points")
    candidates.add_argument("input")
    _json_option(candidates)

    select = subparsers.add_parser("select", help="Write an agent/user selection override plan")
    select.add_argument("input")
    select.add_argument("--point", required=True)
    select.add_argument("--candidate", required=True)
    select.add_argument("--output", required=True)
    select.add_argument("--rationale", default="Explicit CLI override.")
    _json_option(select)

    import_command = subparsers.add_parser(
        "import", allow_abbrev=False, help="Import a supported model into editable Python IR",
    )
    import_command.add_argument("--model", required=True)
    import_command.add_argument("--revision")
    import_command.add_argument("--numerical-profile", default="nncase", help="Explicit importer numerical contract")
    import_command.add_argument("--layer", type=int, default=0)
    import_command.add_argument("--full-model", action="store_true")
    _import_options(import_command)
    _bucket_options(import_command)
    import_command.add_argument("--output", required=True)
    _json_option(import_command)

    stage = subparsers.add_parser("stage", help="Run exactly one named compiler stage")
    stage.add_argument(
        "stage", metavar="STAGE",
        help=f"Built-in stages include {', '.join(stage_names())}. Targets may provide additional stages.",
    )
    stage.add_argument("--input", required=True)
    stage.add_argument("--output", required=True)
    stage.add_argument("--decisions")
    stage.add_argument("--checkpoint", help="Weights for the emit-code stage")
    _codegen_option(stage, default_backend=None, include_cpp_executable_options=False)
    _compiler_options(stage)

    compile_command = subparsers.add_parser(
        "compile", allow_abbrev=False, help="Compile an imported checkpoint end to end",
    )
    compile_source = compile_command.add_mutually_exclusive_group(required=True)
    compile_source.add_argument("--input")
    compile_source.add_argument("--model")
    compile_command.add_argument("--revision")
    compile_command.add_argument(
        "--numerical-profile", help="Importer contract; with --input it must match the saved IR"
    )
    compile_command.add_argument("--layer", type=int, default=0)
    compile_command.add_argument("--full-model", action="store_true")
    _import_options(compile_command)
    compile_command.add_argument(
        "--checkpoint",
        help="Checkpoint root used to materialize weights when compiling an edited --input IR",
    )
    compile_command.add_argument("--output", required=True, help="Artifact output directory")
    compile_command.add_argument("--stop-after")
    compile_command.add_argument("--emit-executable", action="store_true")
    _codegen_option(compile_command, default_backend=None)
    compile_command.add_argument(
        "--execution-policy", choices=(CPU_EXECUTION_POLICY, CPU_WORKER_EXECUTION_POLICY),
        help="cpu-aarch64 execution policy: emulated-grid/v1 (test oracle) or cpu-worker/v1 (OpenMP team)",
    )
    compile_command.add_argument(
        "--worker-count", type=int,
        help="cpu-worker/v1 team size (1..1024); omitted defaults to one worker per host core",
    )
    compile_command.add_argument(
        "--weight-quantization", choices=WEIGHT_QUANTIZATIONS,
        help="cpu-aarch64 weight storage: bf16 (default) or int8 (requires cpu-worker/v1 and the C++ backend)",
    )
    compile_command.add_argument(
        "--checkpoint-integrity-report",
        help="Completed local checkpoint SHA-256 audit to reuse for unchanged source files",
    )
    compile_rdata_cache = compile_command.add_mutually_exclusive_group()
    compile_rdata_cache.add_argument("--rdata-cache-dir")
    compile_rdata_cache.add_argument("--no-rdata-cache", action="store_true")
    _stage_evidence_option(compile_command)
    _compiler_options(compile_command)

    for name in ("resume", "replay"):
        command = subparsers.add_parser(name, help=f"{name.capitalize()} compilation from a Python checkpoint")
        command.add_argument("--input", required=True)
        command.add_argument("--output", required=True)
        command.add_argument("--stop-after")
        command.add_argument("--checkpoint", help="Checkpoint root used to materialize executable rdata")
        command.add_argument(
            "--in-place-gguf",
            action="store_true",
            help="Open GGUF checkpoints with the in-place source-referenced loader used by ggml/Hexagon builds",
        )
        emission = command.add_mutually_exclusive_group()
        emission.add_argument("--emit-executable", action="store_true")
        emission.add_argument(
            "--emit-source", action="store_true",
            help="Render verified Triton source for a bufferized IR artifact without packing weights",
        )
        _codegen_option(command, default_backend=None)
        command.add_argument(
            "--checkpoint-integrity-report",
            help="Completed local checkpoint SHA-256 audit to reuse for unchanged source files",
        )
        rdata_cache = command.add_mutually_exclusive_group()
        rdata_cache.add_argument("--rdata-cache-dir")
        rdata_cache.add_argument("--no-rdata-cache", action="store_true")
        _stage_evidence_option(command)
        _compiler_options(command)

    analyze = subparsers.add_parser(
        "analyze", help="Analyze executable kernels, Triton cache evidence, live traces, or compare analyses")
    analyze.add_argument("--artifact", help="Executable artifact (required for artifact analysis, TTGIR, and trace)")
    analyze.add_argument(
        "subject", nargs="?", choices=("ttgir", "cubin", "diff", "trace"),
        help="Collect TTGIR evidence, analyze a Triton cache, trace live launches, or compare analyses")
    analyze.add_argument("--dump-dir", help="Triton IR dump directory (TRITON_DUMP_DIR) for analyze ttgir")
    analyze.add_argument("--cache-dir", help="Triton cache directory for analyze cubin")
    analyze.add_argument("--target", help="Target for analyze cubin, for example nvidia-sm90")
    analyze.add_argument("--disassemble", action="store_true", help="Use cuobjdump when cached SASS is absent")
    analyze.add_argument("--lhs", help="Before analysis JSON document for analyze diff")
    analyze.add_argument("--rhs", help="After analysis JSON document for analyze diff")
    analyze.add_argument("--device", default="cuda:0", help="Target device for analyze trace")
    analyze.add_argument(
        "--input", action="append", default=[], dest="inputs",
        help="Input tensor .pt path(s) for analyze trace on non-LLM artifacts")
    analyze.add_argument("--prompt-tokens", help="Comma-separated token IDs for analyze trace")
    analyze.add_argument("--prompt-file", help="Prompt suite JSON path for analyze trace")
    analyze.add_argument("--workload", help="Workload key inside --prompt-file for analyze trace")
    analyze.add_argument("--prompt-len", type=int, help="Synthetic prompt length for analyze trace")
    analyze.add_argument(
        "--check-nan", action="store_true",
        help="Check floating-point tensors for NaN/Inf after every synchronized kernel launch")
    analyze.add_argument("--max-calls", type=int, help="Stop analyze trace after N kernel launches")
    analyze.add_argument(
        "--trust-verified", action="store_true",
        help="Reuse verification of a local artifact when loading for analyze trace")
    analyze.add_argument(
        "--ttgir-evidence",
        help="Pinned TTGIR evidence directory; its convert_layout findings join the analysis",
    )
    analyze.add_argument(
        "--pack", action="append", default=[], dest="packs",
        help="Rule pack to run (default: every registered pack)")
    analyze.add_argument(
        "--rule", action="append", default=[], dest="rules",
        help="Rule to run (default: every rule in the selected packs)")
    analyze.add_argument("--format", choices=("json", "markdown"), default="json")
    analyze.add_argument("--output", help="Write the analysis document or report to this path")
    analyze.add_argument(
        "--skip-rdata-verify", action="store_true",
        help="Skip packed-weight payload verification while reading the artifact")
    _json_option(analyze)

    artifact = subparsers.add_parser("artifact", help="Artifact operations")
    artifact_subparsers = artifact.add_subparsers(dest="artifact_command", required=True)
    artifact_verify = artifact_subparsers.add_parser("verify")
    artifact_verify.add_argument("path")
    _json_option(artifact_verify)
    artifact_refresh = artifact_subparsers.add_parser(
        "refresh-codegen", help="Recompile a Triton artifact against its existing verified buffer plan")
    artifact_refresh.add_argument("path")
    artifact_refresh.add_argument("--target", required=True, choices=target_names())
    artifact_refresh.add_argument("--codegen-backend", required=True, choices=("triton",))
    artifact_refresh.add_argument("--input", help="Verified bufferized IR with the same readonly data contract")
    _json_option(artifact_refresh)
    artifact_run = artifact_subparsers.add_parser("run")
    artifact_run.add_argument("path")
    artifact_run.add_argument("--input", action="append", required=True, dest="inputs")
    artifact_run.add_argument("--output", required=True)
    artifact_run.add_argument("--device", default="cuda:0")
    artifact_run.add_argument("--steps", type=int, default=1)
    artifact_run.add_argument(
        "--dump-ttgir",
        help="Dump every compiled program's TTGIR into this directory and pin a hashed manifest")
    _json_option(artifact_run)

    artifact_precompile = artifact_subparsers.add_parser(
        "precompile-cubins",
        help="Precompile and bundle direct-launch kernel binaries (.cubin) into assets/cubins/",
    )
    artifact_precompile.add_argument("path", help="Executable artifact directory")
    artifact_precompile.add_argument("--device", default="cuda:0", help="Target accelerator device (default: cuda:0)")
    artifact_precompile.add_argument(
        "--fast-load", action="store_true",
        help="Skip redundant integrity re-hashing for an already-verified local artifact",
    )
    _json_option(artifact_precompile)

    artifact_export_serve = artifact_subparsers.add_parser(
        "export-serve",
        help="Export a minimal serve-only binary artifact (dense cubins or unpacked Hexagon ggml runtime bundle)",
    )
    artifact_export_serve.add_argument(
        "path", help="Source executable artifact directory or unpacked Hexagon runtime directory (with release.json)",
    )
    artifact_export_serve.add_argument("--output", required=True, help="Output directory for minimal serve artifact")
    artifact_export_serve.add_argument("--device", default="cuda:0", help="Target accelerator device (default: cuda:0)")
    artifact_export_serve.add_argument(
        "--dflash2-checkpoint", type=Path,
        help="Package a local DFlash2 drafter with a compatible speculative verification artifact",
    )
    artifact_export_serve.add_argument(
        "--dflash2-vocab", type=Path,
        help="Draft vocabulary file (defaults to draft_vocab.txt in the drafter directory)",
    )
    artifact_export_serve.add_argument(
        "--prefill-artifact", action="append", default=[],
        help="Optional fixed-token C++ prefill chunk artifact directory with shared leading weights (repeatable)",
    )
    artifact_export_serve.add_argument(
        "--precompile-cubins", action="store_true",
        help="Capture direct-launch cubins on --device before exporting if not already present",
    )
    artifact_export_serve.add_argument(
        "--fast-load", action="store_true",
        help="Skip redundant integrity re-hashing on an already-verified local source artifact",
    )
    artifact_export_serve.add_argument(
        "--hardware", default=None,
        help="Hexagon bundle hardware SKU (default for unpacked Hexagon bundles: qualcomm-x2-elite-extreme)",
    )
    artifact_export_serve.add_argument(
        "--quantization", default=None,
        help="Hexagon bundle quantization label (default: release.json quantization, else q4_k_m)",
    )
    artifact_export_serve.add_argument(
        "--gguf", default=None, help="Hexagon bundle GGUF model file under assets/model/",
    )
    artifact_export_serve.add_argument(
        "--gguf-sha256", default=None, help="Expected SHA-256 of --gguf verified against the bundled file",
    )
    artifact_export_serve.add_argument("--model-family", default=None, help="Hexagon bundle model family label")
    artifact_export_serve.add_argument("--parameter-size", default=None, help="Hexagon bundle parameter size label")
    artifact_export_serve.add_argument(
        "--hardlink-gguf", action=argparse.BooleanOptionalAction, default=True,
        help="Hardlink --gguf instead of copying when on the same filesystem (default: true)",
    )
    _json_option(artifact_export_serve)

    artifact_build_hex = artifact_subparsers.add_parser(
        "build-hexagon",
        help="Compile a GGUF model recipe into one Hexagon program library and ggml-flagos part manifests",
    )
    artifact_build_hex.add_argument("--model", required=True, help="Path to a Hexagon model recipe JSON file")
    artifact_build_hex.add_argument("--target", required=True, help="Hexagon target (hexagon-v73 or hexagon-v81)")
    artifact_build_hex.add_argument("--gguf", required=True, help="Source GGUF model file")
    artifact_build_hex.add_argument("--out", required=True, help="Output directory for library and part manifests")
    artifact_build_hex.add_argument("--context", type=int, help="KV capacity in tokens (multiple of 256)")
    artifact_build_hex.add_argument("--force", action="store_true", help="Re-render every program")
    artifact_build_hex.add_argument("--keep-weights", action="store_true", help="Keep per-part rdata.bin files")
    _json_option(artifact_build_hex)

    artifact_publish = artifact_subparsers.add_parser(
        "publish",
        help="Export a precompiled minimal serve-only binary artifact and publish it to Hugging Face (Option B branch)",
    )
    artifact_publish.add_argument("path", help="Source executable artifact directory")
    artifact_publish.add_argument("--repo", required=True, help="Target Hub repository (owner/repo)")
    artifact_publish.add_argument(
        "--hardware", required=True, help="Exact hardware card model (for example nvidia-rtx5060ti)",
    )
    artifact_publish.add_argument(
        "--quantization", required=True, help="Data type / quantization label (for example nvfp4, iq4_xs, bf16)",
    )
    artifact_publish.add_argument("--model-name", help="Display model name for flagmega-hub.json and README")
    artifact_publish.add_argument("--branch", help="Override variant branch name (default: <hardware>-<quantization>)")
    artifact_publish.add_argument("--checkpoint", help="Optional local checkpoint directory to upload tokenizer/ from")
    artifact_publish.add_argument("--tokenizer-repo", help="Optional upstream Hub repo for tokenizer files")
    artifact_publish.add_argument("--min-vram-gb", type=float, help="Optional minimum VRAM requirement in GB")
    artifact_publish.add_argument("--flagtree-ref", help="Optional pinned FlagTree revision recorded in index")
    artifact_publish.add_argument(
        "--private", action=argparse.BooleanOptionalAction, default=True,
        help="Create/require a private Hugging Face repository (default: true)",
    )
    artifact_publish.add_argument(
        "--endpoint", default="https://huggingface.co", help="Hub endpoint (default: https://huggingface.co)",
    )
    artifact_publish.add_argument("--token", help="Hub token (defaults to HF_TOKEN / HUGGING_FACE_HUB_TOKEN)")
    artifact_publish.add_argument("--token-file", help="Path to a file containing the Hub auth token")
    artifact_publish.add_argument("--staging-dir", help="Temporary staging directory on the same filesystem")
    artifact_publish.add_argument("--workers", type=int, default=8, help="Concurrent upload workers (default: 8)")
    artifact_publish.add_argument(
        "--device", default="cuda:0", help="Accelerator device for precompiling cubins if needed (default: cuda:0)",
    )
    artifact_publish.add_argument(
        "--prefill-artifact", action="append", default=[],
        help="Optional fixed-token C++ prefill chunk artifact directory with shared leading weights (repeatable)",
    )
    artifact_publish.add_argument(
        "--dry-run", action="store_true", help="Export and verify locally without uploading to the Hub",
    )
    _json_option(artifact_publish)

    from flagmega.lint.cli import command as lint_command

    lint_command.add_options(subparsers.add_parser("lint", help=lint_command.HELP))
    add_query_subparser(subparsers)

    opt = subparsers.add_parser("opt", help="SOTA-first optimization workflow")
    _optimize_cli.add_parser(opt)

    from flagmega.serving.transport.server import add_serve_subparser

    add_serve_subparser(subparsers)
    return parser
