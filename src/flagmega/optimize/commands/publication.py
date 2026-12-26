# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Commands that render, publish, and report optimization evidence."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from flagmega.optimize import artifacts as artifacts_mod
from flagmega.optimize import figures as figures_mod
from flagmega.optimize import state as state_mod
from flagmega.optimize.commands.common import _root, _sha256_file
from flagmega.optimize.errors import (
    FigureError,
    TaskError,
)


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
        preview = figures_mod.collect(root)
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
    figures = figures_mod.collect(root)
    bundle_dir = resolved_path.parent / figures_mod.FIGURES_DIR
    published: dict[str, Any] | None = None
    if (bundle_dir.is_dir() or referenced) and bundle_dir.resolve() != figures_mod.figures_dir(root).resolve():
        published = figures_mod.publish(root, bundle_dir, clean=True)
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
        report = figures_mod.collect(root)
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
        report = figures_mod.publish(root, args.output, clean=args.clean)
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
        report = artifacts_mod.publish(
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
