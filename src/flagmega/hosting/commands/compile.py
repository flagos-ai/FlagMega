# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Stable human/agent command-line interface for FlagMega."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from functools import partial
from pathlib import Path
from shutil import copytree
from typing import Any

from flagmega.artifacts import load_artifact, write_artifact, write_multi_bucket_artifact
from flagmega.artifacts.package.multi_bucket import bucket_path
from flagmega.compiler import Compiler
from flagmega.compiler.core.diagnostics import dump_flags_text
from flagmega.compiler.core.importer import Checkpoint, checkpoint_from_path, import_model, import_model_layer
from flagmega.compiler.core.importer.core.model import select_entry
from flagmega.compiler.core.selection import load_plan
from flagmega.compiler.core.stages import get_stage
from flagmega.compiler.targets import get_target
from flagmega.errors import CheckpointError, IRSchemaError, StageError
from flagmega.hosting.commands.checkpoints import _selection_points, _summary
from flagmega.hosting.commands.options import _bucket_index, _options
from flagmega.hosting.commands.response import _ok
from flagmega.ir import IRModule, companion_suffix, emit_module, load_module, verify_module
from flagmega.ir.schemas.shape_bucket import BINDING_KEY, DECLARATION_SCHEMA_V2, shape_bucket_declaration
from flagmega.optimize.telemetry import stage_ir


def _read_import_buckets(specification: str | None) -> dict:
    if specification is None or specification == "default":
        return {}
    path = Path(specification)
    if path.suffix == ".json" or path.is_file():
        return {"shape_bucket": json.loads(path.read_text())}
    ranges = []
    for item in specification.split(","):
        try:
            first, separator, last = item.partition("-")
            low, high = int(first), int(last) if separator else int(first)
        except ValueError as error:
            raise IRSchemaError(f"Invalid bucket interval {item!r}.") from error
        name = "decode" if low == high == 1 else str(low) if low == high else f"{low}-{high}"
        ranges.append((name, low, high))
    return {"buckets": ranges}


def _import_from_args(args: argparse.Namespace) -> IRModule:
    max_num_seqs = args.max_num_seqs
    if (max_num_seqs is None and getattr(args, "bucket", None) == "decode"
            and args.buckets is None and not args.no_shape_bucket):
        max_num_seqs = 1
    options = dict(revision=args.revision, numerical_profile=args.numerical_profile or "nncase",
                   max_num_seqs=max_num_seqs, max_batched_tokens=args.max_batched_tokens,
                   enable_shape_bucket=not args.no_shape_bucket, entry=args.entry,
                   **_read_import_buckets(args.buckets))
    if args.fixed_tokens is not None:
        options["num_tokens"] = args.fixed_tokens
    if args.context_tokens is not None:
        options["context_tokens"] = args.context_tokens
    if args.qsa_query_block is not None:
        options["qsa_query_block"] = args.qsa_query_block
    if getattr(args, "in_place_gguf", False):
        options["in_place_gguf"] = True
    if args.full_model:
        target = getattr(args, "target", None)
        if target is not None and getattr(get_target(target), "codegen_platform", "nvidia") not in {
            "nvidia", "amd", "iluvatar",
        }:
            options["cuda_graph_decode"] = False
        return import_model(args.model, **options)
    return import_model_layer(args.model, layer=args.layer, **options)


def _handle_import(args: argparse.Namespace) -> dict[str, Any]:
    module = _import_from_args(args)
    selection = _bucket_index(args, module)
    if selection is not None:
        declaration = shape_bucket_declaration(module)
        if declaration is None or not declaration["enable"]:
            raise IRSchemaError("Selecting a bucket requires an enabled shape-bucket declaration.")
        key = "bucket" if declaration["schema"] == DECLARATION_SCHEMA_V2 else "segment"
        declaration = {**declaration, key: selection}
        module = verify_module(replace(module, metadata={**module.metadata, "shape_bucket": declaration}))
        shape_bucket_declaration(module)
    output = emit_module(module, args.output)
    return _ok(
        args.command,
        output_semantic_hash=module.semantic_hash,
        outputs=[str(output), str(output.with_suffix(companion_suffix(module)))],
        module=_summary(module),
    )


def _handle_stage(args: argparse.Namespace) -> dict[str, Any]:
    stage = get_stage(args.stage)
    if stage.output_dialect == "artifact":
        return _handle_artifact_stage(args, stage)
    module = load_module(args.input)
    plan = None if args.decisions is None else load_plan(args.decisions)
    compiler = Compiler(_options(args, module))
    result = compiler.run_stage(module, args.stage, plan=plan, output=args.output)
    return _ok(
        args.command,
        input_semantic_hash=module.semantic_hash,
        output_semantic_hash=result.module.semantic_hash,
        outputs=[
            str(result.checkpoint or args.output),
            str(Path(result.checkpoint or args.output).with_suffix(companion_suffix(result.module))),
        ],
        module=_summary(result.module),
        selection_points=_selection_points(result.module),
        dump_flags=dump_flags_text(compiler.options.effective_dump_flags),
    )


def _handle_artifact_stage(args, stage):
    if args.decisions is not None:
        raise StageError("Artifact stages consume a finalized kernel schedule.")
    output = Path(args.output)
    if stage.name == "emit-code":
        module = load_module(args.input, expected_stage=stage.input_stage, expected_dialect="bufferized_tir")
        options = _options(args, module)
        Compiler(options).host.create_session(options, module=module).target.verify_ir(module)
        checkpoint = None if args.checkpoint is None else checkpoint_from_path(args.checkpoint)
        path = stage.run_artifact(partial(
            write_artifact, module, output, target=options.target, checkpoint=checkpoint,
            emit_executable=True, codegen_backend=options.codegen_backend,
        ))
    else:
        source = Path(args.input)
        path = stage.run_artifact(source, verify=load_artifact)
        if source.resolve() != output.resolve():
            path = Path(copytree(path, output))
    return _ok(args.command, stage=stage.name, dialect=stage.output_dialect, outputs=[str(path)])


def _handle_compile(args: argparse.Namespace) -> dict[str, Any]:
    artifact_stop = args.stop_after in {"emit-code", "package"}
    if artifact_stop:
        args.emit_executable = True
    ir_stop = None if artifact_stop else args.stop_after
    options = _options(args)
    codegen_backend = options.codegen_backend
    from flagmega.compiler.core.codegen.cpp.build import validate_cpp_max_registers
    validate_cpp_max_registers(
        args.cpp_max_registers, target=args.target, codegen_backend=codegen_backend,
        emit_executable=args.emit_executable)
    if args.cpp_operator_profile is not None:
        from flagmega.compiler.core.codegen.cpp.operator_profile import validate_option
        validate_option(args.cpp_operator_profile, target=args.target,
                        codegen_backend=codegen_backend, emit_executable=args.emit_executable)
    from_model = args.command == "compile" and args.model is not None
    source = _import_from_args(args) if from_model else load_module(args.input)
    if args.command == "compile" and not from_model:
        source = select_entry(source, args.entry)
        if any(value is not None for value in (
            args.max_batched_tokens, args.max_num_seqs, args.buckets,
            args.fixed_tokens, args.context_tokens, args.qsa_query_block,
        )):
            raise IRSchemaError("Set token bounds, bucket ranges, KV context, and QSA query blocks "
                                "when importing the checkpoint.")
        if args.no_shape_bucket:
            declaration = shape_bucket_declaration(source)
            if BINDING_KEY in source.metadata:
                raise IRSchemaError("Disabling buckets requires a checkpoint before refinement.")
            if declaration is not None:
                source = replace(source, metadata={
                    **source.metadata, "shape_bucket": {**declaration, "enable": False},
                })
    compiler = Compiler(_options(args, source))
    if (args.command == "compile" and args.input is not None and args.numerical_profile is not None
            and args.numerical_profile != source.metadata.get("numerical_contract", "nncase")):
        raise IRSchemaError("--numerical-profile does not match the saved IR; select the contract at import.")
    declaration = shape_bucket_declaration(source)
    checkpoint_path = args.model if from_model else getattr(args, "checkpoint", None)
    fan_out = (args.emit_executable and ir_stop is None and declaration is not None
               and declaration["enable"] and declaration["schema"] == DECLARATION_SCHEMA_V2
               and len(declaration["buckets"]) > 1 and "bucket" not in declaration
               and BINDING_KEY not in source.metadata and compiler.options.shape_bucket_segment is None)
    evidence = None
    with stage_ir.capture(args.dump_stages, executable=args.emit_executable) as capture:
        observer = capture.record if capture is not None else None
        multi = None
        if fan_out:
            multi = compiler.compile_buckets(source, stop_after=ir_stop, on_boundary=observer)
            result = multi.anchor.result
        else:
            result = compiler.compile(source, stop_after=ir_stop, on_boundary=observer)
        if capture is not None:
            capture.check_requested()
        in_place_gguf = bool(getattr(args, "in_place_gguf", False))
        checkpoint = (
            None
            if checkpoint_path is None
            else (
                checkpoint_from_path(checkpoint_path, in_place_gguf=True)
                if in_place_gguf
                else checkpoint_from_path(checkpoint_path)
            )
        )
        integrity_report = getattr(args, "checkpoint_integrity_report", None)
        if integrity_report is not None:
            attach_report = getattr(checkpoint, "attach_integrity_report", None)
            if attach_report is None:
                raise CheckpointError("Checkpoint integrity reports require a safetensors or GGUF checkpoint.")
            attach_report(integrity_report)
        # An early stop writes an editable IR artifact. Keep the original
        # checkpoint available to resume, when readonly buffers exist.
        if (args.stop_after is not None and not args.emit_executable
                and getattr(result.module, "stage", None) != "bufferized_tir"):
            checkpoint = None
        rdata_cache_dir = _rdata_cache_dir(args, checkpoint)
        if multi is not None:
            backend_options = {key: value for key, value in (
                ("cpp_max_registers", args.cpp_max_registers), ("cpp_operator_profile", args.cpp_operator_profile),
            ) if value is not None}
            write = partial(
                write_multi_bucket_artifact,
                multi, args.output, target=args.target, checkpoint=checkpoint,
                codegen_backend=codegen_backend, backend_options=backend_options, rdata_cache_dir=rdata_cache_dir,
            )
        else:
            write = partial(
                write_artifact,
                result.module,
                args.output,
                target=args.target,
                checkpoint=checkpoint,
                emit_executable=args.emit_executable,
                emit_source=getattr(args, "emit_source", False),
                codegen_backend=codegen_backend,
                cpp_max_registers=args.cpp_max_registers,
                cpp_operator_profile=args.cpp_operator_profile,
                dumper=result.diagnostics.dumper,
                rdata_cache_dir=rdata_cache_dir,
            )
        artifact = get_stage("emit-code").run_artifact(write) if args.emit_executable else write()
        if args.emit_executable and args.stop_after != "emit-code":
            get_stage("package").run_artifact(artifact, verify=load_artifact)
        if capture is not None:
            anchor_ir = None if multi is None else artifact / bucket_path(multi.anchor.spec.id) / "ir" / "final.py"
            evidence = capture.publish(artifact, final_ir=anchor_ir)
    return _ok(
        args.command,
        input_semantic_hash=source.semantic_hash,
        output_semantic_hash=result.module.semantic_hash,
        outputs=[str(artifact)],
        module=_summary(result.module),
        reports=[report.to_data() for report in result.reports],
        **({"buckets": [{"id": bucket.spec.id, "ranges": bucket.spec.ranges}
                        for bucket in multi.buckets]} if multi is not None else {}),
        **({"stage": args.stop_after or "package", "dialect": "artifact"} if args.emit_executable else {}),
        dump_flags=dump_flags_text(compiler.options.effective_dump_flags),
        rdata_cache_dir=(None if rdata_cache_dir is None else str(rdata_cache_dir)),
        **({"stage_evidence": str(evidence)} if evidence is not None else {}),
    )


def _rdata_cache_dir(
    args: argparse.Namespace,
    checkpoint: Checkpoint | None,
) -> Path | None:
    """Resolve an explicit cache, the job cache, or the artifact-local default."""

    import os

    if checkpoint is None or bool(getattr(args, "no_rdata_cache", False)):
        return None
    requested = getattr(args, "rdata_cache_dir", None)
    if requested is not None:
        return Path(requested)
    job_cache = os.environ.get("FLAGMEGA_OPT_RDATA_CACHE_DIR")
    if job_cache:
        return Path(job_cache)
    return Path(args.output).parent / ".flagmega-rdata-cache"
