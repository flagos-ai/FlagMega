# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Register publication optimization command arguments."""

from __future__ import annotations


def _register_publication_arguments(subparsers):
    from flagmega.optimize.commands.arguments import _json_option

    figures = subparsers.add_parser(
        "figures", help="Derive the run's figures and dashboard, render one source, or publish a bundle"
    )
    figures_subparsers = figures.add_subparsers(dest="figures_command", required=True)
    collect = figures_subparsers.add_parser(
        "collect", help="Freeze the state and rebuild every figure and the dashboard"
    )
    collect.add_argument("--work-dir")
    _json_option(collect)
    render = figures_subparsers.add_parser("render", help="Validate one figure source and draw its SVG")
    render.add_argument("--work-dir", help="The work directory (default: the nearest run containing the source)")
    render.add_argument("--source", required=True, help="A figure source JSON")
    render.add_argument("--output", help="The SVG to write (default: <source name>.svg beside sources/)")
    _json_option(render)
    publish = figures_subparsers.add_parser(
        "publish", help="Collect the run's figures and publish a self-contained bundle"
    )
    publish.add_argument("--work-dir")
    publish.add_argument(
        "--output", help="Bundle directory (defaults to figures/ in the work directory)"
    )
    publish.add_argument(
        "--clean", dest="clean", action="store_true", default=True,
        help="Remove stale snapshots, sources, data, and SVGs from earlier runs in the output bundle (default)",
    )
    publish.add_argument(
        "--no-clean", dest="clean", action="store_false",
        help="Keep pre-existing files in the output bundle directory",
    )
    _json_option(publish)

    artifact = subparsers.add_parser(
        "artifact", help="Export lightweight reviewable compiler checkpoints without binary weights"
    )
    artifact_subparsers = artifact.add_subparsers(dest="artifact_command", required=True)
    artifact_publish = artifact_subparsers.add_parser(
        "publish",
        help="Publish reviewable IR/TIR checkpoints and generated kernel source into artifacts/",
    )
    artifact_publish.add_argument("--work-dir")
    artifact_publish.add_argument(
        "--artifact",
        help="Executable artifact directory (defaults to the run's verified best artifact)",
    )
    artifact_publish.add_argument(
        "--output",
        help="Target directory (defaults to <work-dir>/artifacts)",
    )
    artifact_publish.add_argument(
        "--subdir",
        help="Optional subdirectory inside --output (for multi-artifact suites such as mtp/verify_t6)",
    )
    artifact_publish.add_argument(
        "--supersedes-artifact-sha256",
        help="Prior digest for this publication entry, supported only when the kernel source bytes match",
    )
    artifact_publish.add_argument(
        "--stage-checkpoint",
        dest="stage_checkpoints",
        action="append",
        default=[],
        metavar="STAGE=PATH",
        help="Explicit Python IR checkpoint to verify and publish under ir/<stage>/final.py; repeatable",
    )
    artifact_publish.add_argument(
        "--clean", dest="clean", action="store_true", default=True,
        help="Remove stale files, .gitkeep, and __pycache__ in the published scope (default)",
    )
    artifact_publish.add_argument(
        "--no-clean", dest="clean", action="store_false",
        help="Keep pre-existing files in the published scope",
    )
    _json_option(artifact_publish)
