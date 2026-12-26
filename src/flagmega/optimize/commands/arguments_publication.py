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

    tuning = subparsers.add_parser(
        "tuning", help="Validate or export declarative schedule tuning rules (TOML/JSON)"
    )
    tuning_subparsers = tuning.add_subparsers(dest="tuning_command", required=True)
    tuning_validate = tuning_subparsers.add_parser(
        "validate", help="Validate a schedule tuning file or target hardware TOML against HardwareModel limits"
    )
    tuning_validate.add_argument("--file", required=True, help="Path to a .toml/.json tuning table or target .toml")
    tuning_validate.add_argument("--target", help="Optional target name to validate target-agnostic rules against")
    _json_option(tuning_validate)

    tuning_export = tuning_subparsers.add_parser(
        "export", help="Validate and export a measured schedule rule to JSON/TOML or a target hardware profile"
    )
    tuning_export.add_argument("--target", required=True, help="Target name (e.g. nvidia-sm120)")
    tuning_export.add_argument("--op-kind", default="matmul", help="Schedule problem op_kind (default: matmul)")
    tuning_export.add_argument("--variant", help="Optional kernel variant scope for specialized rules")
    tuning_export.add_argument("--dtype", help="Activation dtype filter (e.g. bfloat16, float16, float32)")
    tuning_export.add_argument("--weight-encoding", help="Quantization encoding filter (e.g. q6_k, nvfp4, q4_0, q8_0)")
    tuning_export.add_argument("--activation-encoding", help="Activation quantization encoding filter")
    tuning_export.add_argument("--fusion-role", help="Fusion role filter (e.g. matmul_epilogue)")
    tuning_export.add_argument("--m-range", help="M dimension filter as INT or MIN,MAX")
    tuning_export.add_argument("--n-range", help="N dimension filter as INT or MIN,MAX")
    tuning_export.add_argument("--k-range", help="K dimension filter as INT or MIN,MAX")
    tuning_export.add_argument("--tile-m", type=int, required=True, help="Tile M extent")
    tuning_export.add_argument("--tile-n", type=int, required=True, help="Tile N extent")
    tuning_export.add_argument("--tile-k", type=int, required=True, help="Tile K extent")
    tuning_export.add_argument("--split-k", type=int, default=1, help="Split-K factor (default: 1)")
    tuning_export.add_argument("--num-warps", type=int, default=1, help="Warps per block (default: 1)")
    tuning_export.add_argument("--num-stages", type=int, default=1, help="Pipeline stages (default: 1)")
    tuning_export.add_argument("--vector-width", type=int, default=1, help="Vector width (default: 1)")
    tuning_export.add_argument("--use-pdl", action="store_true", help="Enable programmatic dependent launch")
    tuning_export.add_argument("--layout-hint", help="Optional layout hint (e.g. swizzled_mma)")
    tuning_export.add_argument("--maxnreg", type=int, help="Optional per-thread register cap")
    tuning_export.add_argument(
        "--extra-param", dest="extra_params", action="append", default=[], metavar="KEY=VALUE",
        help="Optional extra rule parameter (repeatable)",
    )
    tuning_export.add_argument("--rationale", required=True, help="Measured evidence rationale for this rule")
    tuning_export.add_argument("--output", help="Output .toml or .json tuning table path (appends if file exists)")
    tuning_export.add_argument(
        "--append-target-toml", action="store_true",
        help="Append the validated [[schedule_rules]] block directly to targets/<vendor>/<arch>.toml",
    )
    _json_option(tuning_export)

    tuning_export_fusion = tuning_subparsers.add_parser(
        "export-fusion", help="Validate and export a declarative fusion rule to JSON/TOML or a target hardware profile"
    )
    tuning_export_fusion.add_argument("--target", required=True, help="Target name (e.g. nvidia-sm120)")
    tuning_export_fusion.add_argument(
        "--pattern", required=True,
        help="Fusion pattern (matmul_epilogue, norm_quant, elementwise_chain, norm_rope, residual_norm)",
    )
    tuning_export_fusion.add_argument(
        "--action", default="prefer", choices=("allow", "forbid", "prefer"),
        help="Rule action (default: prefer)",
    )
    tuning_export_fusion.add_argument("--dtype", help="Activation dtype filter")
    tuning_export_fusion.add_argument("--weight-encoding", help="Quantization encoding filter (e.g. q8_0, nvfp4)")
    tuning_export_fusion.add_argument("--m-range", help="M dimension filter as INT or MIN,MAX")
    tuning_export_fusion.add_argument("--n-range", help="N dimension filter as INT or MIN,MAX")
    tuning_export_fusion.add_argument("--ops-range", help="Chain op count filter as INT or MIN,MAX")
    tuning_export_fusion.add_argument("--min-savings-bytes", type=int, help="Minimum elided intermediate bytes")
    tuning_export_fusion.add_argument("--min-benefit-us", type=float, help="Minimum net benefit in microseconds")
    tuning_export_fusion.add_argument("--max-region-ops", type=int, help="Maximum ops in fused region")
    tuning_export_fusion.add_argument("--max-live-intermediates", type=int, help="Maximum live external captures")
    tuning_export_fusion.add_argument("--rationale", required=True, help="Measured evidence rationale for this rule")
    tuning_export_fusion.add_argument("--output", help="Output .toml or .json fusion tuning table path")
    tuning_export_fusion.add_argument(
        "--append-target-toml", action="store_true",
        help="Append the validated [[fusion_rules]] block directly to targets/<vendor>/<arch>.toml",
    )
    _json_option(tuning_export_fusion)
