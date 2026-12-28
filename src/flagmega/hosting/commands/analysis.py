# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Stable human/agent command-line interface for FlagMega."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from flagmega.errors import FlagMegaError
from flagmega.hosting.commands.response import _ok


def _analysis_output(args: argparse.Namespace, command: str, key: str, data: dict, report: str, **fields):
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        text = report if args.format == "markdown" else json.dumps(data, indent=2, sort_keys=True) + "\n"
        output.write_text(text, encoding="utf-8")
    return _ok(command, format=args.format, report=report, **{key: data}, **fields)


def _run_analysis_cubin(args: argparse.Namespace) -> dict[str, Any]:
    from flagmega.analyze import collect_cubin_facts, render_cubin_report, run_cubin_analysis

    if not args.cache_dir:
        raise FlagMegaError("analyze cubin requires --cache-dir DIR.")
    facts = collect_cubin_facts(
        args.cache_dir, artifact=args.artifact, target=args.target, disassemble=args.disassemble,
        verify_rdata_payload=not args.skip_rdata_verify,
    )
    document = run_cubin_analysis(facts, packs=args.packs, rules=args.rules)
    return _analysis_output(
        args, "analyze.cubin", "analysis", document.to_data(), render_cubin_report(document), artifact=facts.artifact,
    )


def _run_analysis_diff(args: argparse.Namespace) -> dict[str, Any]:
    from flagmega.analyze import diff_analysis_documents, render_diff_report

    if not args.lhs or not args.rhs:
        raise FlagMegaError("analyze diff requires --lhs FILE and --rhs FILE.")
    try:
        lhs, rhs = (json.loads(Path(path).read_text(encoding="utf-8")) for path in (args.lhs, args.rhs))
    except (OSError, ValueError) as error:
        raise FlagMegaError(f"Cannot read analysis JSON: {error}.") from error
    diff = diff_analysis_documents(lhs, rhs)
    return _analysis_output(args, "analyze.diff", "diff", diff, render_diff_report(diff))


def _run_analysis_trace(args: argparse.Namespace) -> dict[str, Any]:
    from flagmega.analyze import render_trace_report, run_trace_analysis

    if not args.artifact:
        raise FlagMegaError("analyze trace requires --artifact DIR.")
    document = run_trace_analysis(
        args.artifact,
        device=args.device,
        input_paths=tuple(args.inputs),
        prompt_tokens=args.prompt_tokens,
        prompt_file=args.prompt_file,
        workload=args.workload,
        prompt_len=args.prompt_len,
        check_nan=bool(args.check_nan),
        max_calls=args.max_calls,
        trust_verified=bool(args.trust_verified),
    )
    return _analysis_output(
        args, "analyze.trace", "trace", document.to_data(), render_trace_report(document), artifact=document.artifact,
    )


def _run_analyze(args: argparse.Namespace) -> dict[str, Any]:
    if args.subject == "cubin":
        return _run_analysis_cubin(args)
    if args.subject == "diff":
        return _run_analysis_diff(args)
    if args.subject == "trace":
        return _run_analysis_trace(args)
    if not args.artifact:
        raise FlagMegaError("Artifact analysis and analyze ttgir require --artifact DIR.")
    if args.subject == "ttgir":
        from flagmega.analyze.ttgir import collect_ttgir_evidence, write_ttgir_evidence

        if not args.dump_dir:
            raise FlagMegaError("analyze ttgir requires --dump-dir DIR (Triton's TRITON_DUMP_DIR).")
        if not args.output:
            raise FlagMegaError("analyze ttgir requires --output DIR for the pinned evidence.")
        evidence = collect_ttgir_evidence(args.artifact, args.dump_dir)
        manifest = write_ttgir_evidence(evidence, args.output, dump_dir=args.dump_dir)
        return _ok(
            "analyze.ttgir",
            artifact=evidence.artifact,
            target=evidence.target,
            evidence=manifest,
            output=str(Path(args.output).resolve()),
        )

    from flagmega.analyze import (
        collect_artifact_facts,
        collect_ttgir_facts,
        render_report,
        render_ttgir_report,
        require_matching_artifact,
        run_analysis,
        run_ttgir_analysis,
    )

    facts = collect_artifact_facts(
        args.artifact, verify_rdata_payload=not args.skip_rdata_verify)
    requested_packs = tuple(args.packs)
    # ``--ttgir-evidence`` makes the TTGIR pack directly selectable on the
    # ordinary analyze command. This keeps the command useful for callers
    # that already have a pinned evidence directory while preserving the
    # artifact-only subject check when evidence is absent.
    ttgir_only = bool(args.ttgir_evidence and requested_packs and
                      set(requested_packs) <= {"triton-ttgir-v1"})
    if ttgir_only:
        data = None
        report = None
    else:
        document = run_analysis(facts, packs=requested_packs, rules=tuple(args.rules))
        data = document.to_data()
        report = render_report(document)
    ttgir_data: dict[str, Any] | None = None
    ttgir_report: str | None = None
    if args.ttgir_evidence:
        ttgir_facts = collect_ttgir_facts(args.ttgir_evidence)
        require_matching_artifact(ttgir_facts, facts)
        ttgir_document = run_ttgir_analysis(
            ttgir_facts,
            packs=requested_packs if ttgir_only else (),
            rules=tuple(args.rules),
        )
        ttgir_data = ttgir_document.to_data()
        ttgir_report = render_ttgir_report(ttgir_document)
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        if args.format == "markdown":
            text = (report if ttgir_report is None else ttgir_report) if report is None else (
                report if ttgir_report is None else report + "\n" + ttgir_report
            )
        else:
            payload = data if ttgir_data is None else (
                ttgir_data if data is None else {"artifact": data, "ttgir": ttgir_data}
            )
            text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
        output.write_text(text, encoding="utf-8")
    fields: dict[str, Any] = {
        "artifact": facts.artifact,
        "format": args.format,
        "analysis": ttgir_data if data is None else data,
        "report": ttgir_report if report is None else report,
    }
    if ttgir_data is not None:
        fields["ttgir"] = {
            "analysis": ttgir_data,
            "report": ttgir_report,
            "evidence": str(Path(args.ttgir_evidence).resolve()),
        }
    return _ok("analyze", **fields)
