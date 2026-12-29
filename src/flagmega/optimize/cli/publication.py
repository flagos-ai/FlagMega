# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Commands that render, publish, and report optimization evidence."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from flagmega import lint
from flagmega.optimize import state as state_mod
from flagmega.optimize import workers as jobs
from flagmega.optimize.cli.common import _current_state, _root, _sha256_file, _verify_artifact
from flagmega.optimize.core.errors import (
    ArtifactCheckError,
    FigureError,
    TaskError,
)
from flagmega.optimize.gates import generalization as generalization_gate
from flagmega.optimize.publishing import figures as figures_mod
from flagmega.optimize.telemetry import stage_ir
from flagmega.optimize.workflow import brief as brief_mod
from flagmega.optimize.workflow import publish as publish_workflow


def _cmd_report(args: argparse.Namespace) -> tuple[dict[str, Any], list[str]]:
    root = _root(args)
    path = Path(args.file)
    if not path.is_file():
        raise TaskError(f"report {path} does not exist")
    resolved_path = path.expanduser().resolve()
    resolved = str(resolved_path)
    text = resolved_path.read_text(encoding="utf-8")
    referenced = sorted(set(figures_mod._REPORT_FIGURE_LINK.findall(text)))
    if referenced:
        preview = publish_workflow.collect_figures(root)
        available = {item["name"] for item in preview["figures"]}
        missing_refs = [name for name in referenced if name not in available]
        if missing_refs:
            raise FigureError(
                f"report embeds figures/{', figures/'.join(missing_refs)}.svg, "
                f"which the current run state does not derive (available: {', '.join(sorted(available)) or 'none'})"
            )
    digest = _sha256_file(resolved_path)
    state = state_mod.apply_event(
        root,
        {"type": "record_report", "path": resolved, "sha256": digest},
    )
    figures = publish_workflow.collect_figures(root)
    bundle_dir = resolved_path.parent / figures_mod.FIGURES_DIR
    published: dict[str, Any] | None = None
    if (bundle_dir.is_dir() or referenced) and bundle_dir.resolve() != figures_mod.figures_dir(root).resolve():
        published = publish_workflow.publish_figures(root, bundle_dir, clean=True)
    problems = figures_mod.verify_report_figures(resolved_path)
    if problems:
        raise FigureError("; ".join(problems))
    verdict = state["report"]["verdict"]
    lines = [
        f"report {resolved}",
        f"sha256: {digest}",
        f"verdict: {verdict}",
        f"figures: {figures['dashboard']} (state revision {figures['revision']})",
    ]
    figures_payload: dict[str, Any] = {
        "dashboard": figures["dashboard"],
        "revision": figures["revision"],
    }
    if published is not None:
        figures_payload["published"] = published["output"]
        figures_payload["snapshot"] = published["snapshot"]
        lines.append(f"published figures: {published['output']} (pinned {Path(published['snapshot']).name})")
    return (
        {
            "path": resolved,
            "sha256": digest,
            "verdict": verdict,
            "figures": figures_payload,
        },
        lines,
    )


def _cmd_figures(args: argparse.Namespace) -> tuple[dict[str, Any], list[str]]:
    if args.figures_command == "collect":
        root = _root(args)
        report = publish_workflow.collect_figures(root)
        lines = [
            f"figures under {figures_mod.figures_dir(root)} (state revision {report['revision']})"
        ]
        lines += [f"  {item['name']}: {item['svg']}" for item in report["figures"]]
        if not report["figures"]:
            lines.append("  no figure yet: record a verified baseline first")
        lines.append(f"dashboard: {report['dashboard']}")
        return report, lines
    if args.figures_command == "render":
        target = figures_mod.render_source(args.source, args.output)
        return {"source": args.source, "svg": str(target)}, [f"rendered {target}"]
    if args.figures_command == "publish":
        root = _root(args)
        report = publish_workflow.publish_figures(root, args.output, clean=args.clean)
        lines = [f"published {len(report['figures'])} figure(s) to {report['output']}"]
        lines += [f"  {name}" for name in report["figures"]]
        lines.append(f"pinned state: {report['snapshot']}")
        if report.get("removed"):
            lines.append(f"removed {len(report['removed'])} stale file(s)")
        return report, lines
    raise TaskError(f"unknown figures command {args.figures_command!r}")


def _cmd_artifact(args: argparse.Namespace) -> tuple[dict[str, Any], list[str]]:
    if args.artifact_command == "publish":
        root = _root(args)
        report = publish_workflow.publish_artifacts(
            root,
            artifact=args.artifact,
            output=args.output,
            subdir=args.subdir,
            stage_checkpoints=args.stage_checkpoints,
            clean=args.clean,
            supersedes_artifact_sha256=args.supersedes_artifact_sha256,
        )
        lines = [
            f"published {len(report['files'])} reviewable file(s) to {report['output']} "
            f"(entry {report['entry']}, artifact {report['artifact_sha256'][:12]})"
        ]
        lines += [f"  {rel}" for rel in report["files"]]
        return report, lines
    raise TaskError(f"unknown artifact command {args.artifact_command!r}")


def _record_artifact(root: Path, args: argparse.Namespace) -> tuple[dict[str, Any], list[str]]:
    path = Path(args.path).expanduser().resolve()
    manifest = path / "artifact.json"
    if not manifest.is_file():
        raise TaskError(
            f"{path} has no artifact.json; build it with "
            f"`flagmega compile ... --emit-executable --output {path}` first"
        )
    before = _sha256_file(manifest)
    event: dict[str, Any] = {
        "type": "record_artifact",
        "path": str(path),
        "artifact_sha256": before,
        "verify_exit_code": 0,
        "verified": True,
    }
    # Refuse an illegal record before spending time on verification.
    state_mod.transition(_current_state(root), event)

    receipt = _verify_artifact(path, args.verify_timeout)
    if _sha256_file(manifest) != before:
        raise ArtifactCheckError(f"{manifest} changed while it was verified; record the artifact again")
    event["verify_exit_code"] = int(receipt["exit_code"])
    executable = receipt.get("status") == "executable" and receipt.get("codegen") is True
    event["verified"] = bool(receipt["ok"]) and receipt["exit_code"] == 0 and executable
    if not event["verified"] and event["verify_exit_code"] == 0:
        event["verify_exit_code"] = 50
    event["verify_report"] = json.dumps(receipt, sort_keys=True)
    if event["verified"]:
        evidence = generalization_gate.evaluate_generalization_gate()
        if not evidence["ok"]:
            details = []
            if (evidence.get("hygiene") or {}).get("violations"):
                first = evidence["hygiene"]["violations"][0]
                details.append(f"{first['path']}:{first['line']} {first['rule']} ({first['match']})")
            details.extend(
                f"{case['target']} {case['shape']}: {case['error']}"
                for case in (evidence.get("heterogeneous_compile") or {}).get("cases", ()) if not case["ok"]
            )
            summary = "; ".join((evidence["summary"], *details))
            raise TaskError(f"Generalization gate failed: {summary}")
        event["generalization"] = {
            key: evidence[key] for key in ("schema", "ok", "summary")
        }
        if _sha256_file(manifest) != before:
            raise ArtifactCheckError(f"{manifest} changed during the generalization gate; record the artifact again")
        architecture = lint.evaluate_lint_gate(lint.find_repo_root())
        if architecture["ok"] is not True:
            details = [
                f"{item['path']}:{item['line']} {item['rule']} ({item['message']})"
                for item in architecture["findings"][:5]
            ]
            summary = "; ".join((architecture["summary"], *details))
            raise TaskError(f"Architecture gate failed: {summary}")
        event["architecture"] = {key: architecture[key] for key in ("schema", "ok", "summary")}
        if _sha256_file(manifest) != before:
            raise ArtifactCheckError(f"{manifest} changed during the architecture gate; record the artifact again")
    state = state_mod.apply_event(root, event)
    loop_id = state["loop"]["id"]
    data = {
        "artifact": str(path),
        "artifact_sha256": before,
        "verified": event["verified"],
        "verify": receipt,
        "loop": loop_id,
    }
    if not event["verified"]:
        if receipt["ok"] and not executable:
            if receipt.get("status") != "executable":
                detail = (
                    f"it verifies as {receipt.get('status') or 'unknown'}, not executable; "
                    "rebuild with `--emit-executable`"
                )
            else:
                detail = (
                    "it verifies as executable without a codegen descriptor; "
                    "rebuild with `--emit-executable`"
                )
        else:
            detail = receipt["error"] or "no report"
        raise ArtifactCheckError(
            f"`flagmega artifact verify {path}` failed (exit {receipt['exit_code']}): "
            f"{detail}; recorded as unverified for loop {loop_id}"
        )
    data["generalization"] = event["generalization"]
    data["architecture"] = event["architecture"]
    lines = [f"artifact {path} verified (sha256 {before[:12]}) for loop {loop_id}"]
    stage_manifest = stage_ir.find_manifest(jobs.jobs_root(root), before)
    if stage_manifest is not None:
        data["stage_evidence"] = str(stage_manifest)
        lines.append(f"stage IR evidence: {stage_manifest}")
    return data, [*lines, "next: " + brief_mod.next_action(state)]


