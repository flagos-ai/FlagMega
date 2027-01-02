# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Stable human/agent command-line interface for FlagMega."""

from __future__ import annotations

import argparse
from pathlib import Path

from flagmega.compiler.core.diagnostics import DumpFlags, parse_dump_flags
from flagmega.compiler.core.options import CompileOptions, parse_placement
from flagmega.compiler.targets import get_target, target_names
from flagmega.errors import IRSchemaError
from flagmega.ir import IRModule
from flagmega.ir.schemas.shape_bucket import (
    DECLARATION_SCHEMA_V2,
    _bucket_spec_index,
    shape_bucket_declaration,
    shape_bucket_specs,
)


def _json_option(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--json", action="store_true", dest="json_output")


def _stage_evidence_option(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--dump-stages", metavar="all|none|STAGE,...",
        help="Keep all or selected IR stage boundaries in the opt job directory, or disable capture with 'none'. "
        "Executable builds in a job capture distribution and bufferized TIR boundaries by default.",
    )


def _codegen_option(
    parser: argparse.ArgumentParser,
    *,
    default_backend: str | None = "triton",
    include_cpp_executable_options: bool = True,
) -> None:
    from flagmega.hosting import default_compiler_host

    help_text = (
        f"Executable source backend (default: {default_backend})"
        if default_backend is not None
        else "Select the backend for backend-specific passes and proposals. Omitting this option leaves "
        "codegen_backend unset (None) and preserves target-defined stage defaults. An explicit backend such "
        "as cpp can change which rewrites run."
    )
    if default_backend is None and include_cpp_executable_options:
        help_text = "Executable source backend (default: target backend or triton)"
    parser.add_argument(
        "--codegen-backend",
        choices=default_compiler_host().codegen_backends.names,
        default=default_backend,
        help=help_text,
    )
    if include_cpp_executable_options:
        parser.add_argument("--cpp-operator-profile", choices=("cta-globaltimer-v1", "cta-globaltimer-v2"),
                            help="Separate eager diagnostic operator timestamps; ordinary timing ineligible")
        parser.add_argument("--cpp-max-registers", type=int,
                            help="Optional NVIDIA executable C++ register limit per thread (1..255)")


def _import_options(parser: argparse.ArgumentParser) -> None:
    buckets = parser.add_mutually_exclusive_group()
    buckets.add_argument("--buckets", help="Comma-separated inclusive token ranges or a ShapeBucket/v2 JSON file")
    buckets.add_argument("--no-shape-bucket", action="store_true", help="Compile the full bounded dynamic interval")
    parser.add_argument("--max-num-seqs", type=int, help="Maximum active sequences and selected logits rows")
    parser.add_argument("--max-batched-tokens", type=int, help="Upper bound on the total input tokens in one call")
    parser.add_argument("--fixed-tokens", type=int, help="Fixed tokens per call for static decode/verify/prefill")
    parser.add_argument("--context-tokens", type=int, help="KV cache capacity in tokens for model import")
    parser.add_argument("--qsa-query-block", type=int,
                        help="Opt-in QSA query block size for shared sparse-attention selection")
    parser.add_argument("--entry", help="Select a named function from the imported module")
    parser.add_argument(
        "--in-place-gguf",
        action="store_true",
        help="Open GGUF checkpoints with the in-place source-referenced loader used by ggml/Hexagon builds",
    )


def _bucket_options(parser: argparse.ArgumentParser) -> None:
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--bucket", help="Select one bucket by id or zero-based index")
    selection.add_argument("--shape-bucket-segment", type=int, help="Select a shape bucket by segment index")


def _compiler_options(parser: argparse.ArgumentParser) -> None:
    from flagmega.hosting import default_compiler_host

    parser.add_argument("--target", choices=target_names(), default="nvidia-sm90")
    parser.add_argument(
        "--topology",
        choices=("auto", *sorted(default_compiler_host().topology_presets)),
        help="Device topology profile preset or 'auto' to probe the active GPU; "
             "updates default placement unless --placement is also given",
    )
    parser.add_argument(
        "--placement",
        type=parse_placement,
        help="Physical placement, for example cyx=4x8x16/cbb",
    )
    parser.add_argument("--work-dir")
    parser.add_argument("--heterogeneous-protocol", help="Override the target heterogeneous execution protocol")
    parser.add_argument(
        "--bufferize-opt-level",
        choices=("fast", "optimized"),
        help="Buffer allocation: fast (first-fit) or optimized (SAT). If omitted, use the target default "
        "for a new allocation or preserve the saved level on resume. Resume before Bufferize to change it.",
    )
    parser.add_argument(
        "--dump-flags",
        type=parse_dump_flags,
        default=DumpFlags.NONE,
        metavar="FLAGS",
        help="Comma-separated dump categories (pass-ir,compile,rewrite,egraph-cost,evaluator,schedule,codegen or all)",
    )
    parser.add_argument(
        "--emit-every-stage",
        action="store_true",
        help="Compatibility alias that adds the compile dump flag",
    )
    parser.add_argument("--require-review", action="store_true")
    _bucket_options(parser)
    parser.add_argument(
        "--offload",
        choices=("none", "auto", "host"),
        default=None,
        help="Expert weight offloading policy: none (keep all weights resident), auto (offload when exceeding "
             "weight budget), or host (always plan tiered host-offloaded expert banks).",
    )
    parser.add_argument(
        "--weight-budget-mib",
        type=int,
        help="Per-chip device weight budget in MiB for automatic/host expert offloading.",
    )
    parser.add_argument(
        "--expert-profile",
        type=Path,
        help="Optional frequency-ranked expert profile used to select resident experts.",
    )
    parser.add_argument(
        "--dynamic-expert-slots",
        type=int,
        help="Optional number of dynamic CLOCK/LRU resident expert cache slots per layer (0..256).",
    )
    parser.add_argument("--require-adapter-free", action="store_true",
                        help="Require zero runtime representation adapters after packing and distribution")
    _json_option(parser)


def _options(args: argparse.Namespace, module: IRModule | None = None) -> CompileOptions:
    codegen_backend = getattr(args, "codegen_backend", None)
    if codegen_backend is None and (args.command in {"compile", "resume", "replay"}
                                    or getattr(args, "stage", None) == "emit-code"):
        target = get_target(args.target)
        codegen_backend = getattr(target, "codegen_backend", None) or target.hardware.default_backend
    return CompileOptions(
        target=args.target,
        emit_every_stage=bool(args.emit_every_stage),
        require_review=bool(args.require_review),
        work_dir=None if args.work_dir is None else Path(args.work_dir),
        dump_flags=DumpFlags(args.dump_flags),
        bufferize_opt_level=args.bufferize_opt_level,
        heterogeneous_protocol=getattr(args, "heterogeneous_protocol", None),
        placement=args.placement,
        topology=getattr(args, "topology", None),
        codegen_backend=codegen_backend,
        shape_bucket_segment=(
            getattr(args, "shape_bucket_segment", None) if module is None else _bucket_index(args, module)
        ),
        require_adapter_free=args.require_adapter_free,
        execution_policy=getattr(args, "execution_policy", None),
        worker_count=getattr(args, "worker_count", None),
        weight_quantization=getattr(args, "weight_quantization", None),
        offload_policy=getattr(args, "offload", None),
        weight_budget_mib=getattr(args, "weight_budget_mib", None),
        expert_profile=getattr(args, "expert_profile", None),
        dynamic_expert_slots=getattr(args, "dynamic_expert_slots", None),
    )


def _bucket_index(args: argparse.Namespace, module: IRModule) -> int | None:
    if args.bucket is None:
        return args.shape_bucket_segment
    declaration = shape_bucket_declaration(module)
    if declaration is None or not declaration["enable"]:
        raise IRSchemaError("--bucket requires an enabled shape-bucket declaration.")
    selector = args.bucket
    if declaration["schema"] != DECLARATION_SCHEMA_V2:
        if not selector.isdecimal():
            raise IRSchemaError("Legacy shape buckets require an integer index.")
        return int(selector)
    ids = tuple(spec.id for spec in shape_bucket_specs(declaration))
    if selector not in ids and selector.isdecimal():
        selector = int(selector)
    return _bucket_spec_index(ids, selector)
