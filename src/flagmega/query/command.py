# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Command-line interface for repository source queries."""

from __future__ import annotations

import argparse
import json
import sys

from flagmega.cli_schema import CLI_SCHEMA
from flagmega.errors import ArtifactError
from flagmega.lint.core.sources import find_repo_root
from flagmega.query import domain
from flagmega.query.artifact import query_artifact, query_kernel
from flagmega.query.graph import build_codebase_graph

_HELP = "Inspect FlagMega source, architecture, registries, and change recipes"
_LOOKUPS = {
    "op": ("name", False, "Find operator definitions and references"),
    "target": ("name", True, "List or inspect built-in targets"),
    "stage": ("name", True, "List or inspect pipeline stages"),
    "ext": ("protocol", True, "Find extension contracts and implementations"),
    "recipe": ("task", True, "List or inspect change recipes"),
    "deps": ("target", False, "Find module or package dependencies"),
    "symbols": ("target", False, "List source symbols in a module or package"),
}


def add_query_subparser(subparsers) -> None:
    parser = subparsers.add_parser("query", help=_HELP, description=_HELP)
    queries = parser.add_subparsers(dest="query_command", required=True)
    for name, (argument, optional, help_text) in _LOOKUPS.items():
        command = queries.add_parser(name, help=help_text)
        command.add_argument(argument, **({"nargs": "?"} if optional else {}))
    where = queries.add_parser("where", help="Find the canonical placement for a source role")
    where.add_argument("--role", required=True)
    where.add_argument("--platform", metavar="VENDOR/ARCH")
    where.add_argument("--category")
    where.add_argument("--dtype")
    radar = queries.add_parser("radar", help="Rank source architecture and complexity metrics")
    radar.add_argument("--top", type=int, default=15, metavar="N")
    artifact = queries.add_parser("artifact", help="Inspect an artifact's kernel summary, generated source or IR")
    artifact.add_argument("artifact_dir")
    artifact.add_argument("--kernel")
    artifact.add_argument("--section", choices=("summary", "source", "ir"), default="summary")
    artifact.add_argument("--max-lines", type=int, default=200, metavar="N")
    kernel = queries.add_parser("kernel", help="Trace a kernel or operator name through compiler source")
    kernel.add_argument("name")
    kernel.add_argument("--artifact")
    schedule = queries.add_parser(
        "schedule", help="Inspect target TOML hardware limits, calibration, and declarative [[schedule_rules]]"
    )
    schedule.add_argument("--target", help="Filter by target name (e.g. nvidia-sm120)")
    schedule.add_argument("--variant", help="Filter by rule variant (exact or substring)")
    schedule.add_argument("--op-kind", help="Filter by schedule problem op_kind (e.g. matmul, grouped_matmul)")
    schedule.add_argument("--weight-encoding", help="Filter by quantization encoding (e.g. q6_k, nvfp4, q4_0, q8_0)")
    schedule.add_argument("--dtype", help="Resolve a shape with this element dtype (e.g. bfloat16)")
    schedule.add_argument("--m", type=int, help="Resolve a shape with this M dimension")
    schedule.add_argument("--n", type=int, help="Resolve a shape with this N dimension")
    schedule.add_argument("--k", type=int, help="Resolve a shape with this K dimension")
    schedule.add_argument("--nbytes", type=int, help="Resolve a shape with this tensor byte size")
    schedule.add_argument("--elements", type=int, help="Resolve a shape with this element count")
    schedule.add_argument(
        "--allowed-variants",
        help="Comma-separated legal variants for TOML variant+tile resolution",
    )
    schedule.add_argument(
        "--format",
        choices=("text", "table", "tree", "mermaid"),
        default="text",
        dest="output_format",
        help="Visual rendering format for schedule rules (ignored when --json is set)",
    )
    fusion = queries.add_parser(
        "fusion", help="Inspect target TOML [fusion] policies, disabled rewrites, and [[fusion_rules]]"
    )
    fusion.add_argument("--target", help="Filter by target name (e.g. nvidia-sm120)")
    fusion.add_argument("--pattern", help="Filter by fusion pattern (e.g. matmul_epilogue, norm_quant, norm_rope)")
    fusion.add_argument("--action", choices=("allow", "forbid", "prefer"), help="Filter by rule action")
    for command in queries.choices.values():
        command.add_argument("--json", action="store_true", dest="json_output", help="Emit the stable JSON envelope")


def _result(args: argparse.Namespace) -> dict:
    command = args.query_command
    if command == "where":
        return domain.query_where(args.role, args.platform, args.category, args.dtype)
    if command == "recipe":
        return domain.query_recipe(args.task)
    if command == "artifact":
        return query_artifact(args.artifact_dir, kernel=args.kernel, section=args.section, max_lines=args.max_lines)
    root = find_repo_root()
    if command == "schedule":
        allowed = (
            tuple(item.strip() for item in args.allowed_variants.split(",") if item.strip())
            if args.allowed_variants
            else None
        )
        return domain.query_schedule(
            root,
            target=args.target,
            variant=args.variant,
            op_kind=args.op_kind,
            weight_encoding=args.weight_encoding,
            dtype=args.dtype,
            m=args.m,
            n=args.n,
            k=args.k,
            nbytes=args.nbytes,
            elements=args.elements,
            allowed_variants=allowed,
        )
    if command == "fusion":
        return domain.query_fusion(root, target=args.target, pattern=args.pattern, action=args.action)
    graph = build_codebase_graph(root)
    if command == "radar":
        return domain.query_radar(graph, args.top)
    if command == "deps":
        return domain.query_deps(graph, args.target)
    if command == "symbols":
        return domain.query_symbols(graph, args.target)
    if command == "kernel":
        return query_kernel(graph, root, args.name, artifact=args.artifact)
    handlers = {
        "op": domain.query_op, "target": domain.query_target, "stage": domain.query_stage, "ext": domain.query_ext,
    }
    return handlers[command](graph, root, getattr(args, _LOOKUPS[command][0]))


def _text(value, indent: str = ""):
    if isinstance(value, dict):
        for key, item in value.items():
            if isinstance(item, (tuple, list, dict)) and item:
                yield f"{indent}{key.replace('_', ' ')}"
                yield from _text(item, indent + "  ")
            elif item is not None and not isinstance(item, (tuple, list, dict)):
                yield f"{indent}{key.replace('_', ' ')}  {item}"
    elif isinstance(value, (tuple, list)):
        for item in value:
            if isinstance(item, dict):
                summary = item.get("id") or item.get("name") or item.get("module")
                if "path" in item:
                    location = item["path"] + (f":{item['line']}" if "line" in item else "")
                    yield f"{indent}- {summary}  {location}" if summary else f"{indent}- {location}"
                else:
                    yield f"{indent}- {summary}" if summary else f"{indent}-"
                yield from _text({k: v for k, v in item.items() if k not in {"id", "name", "module", "path", "line"}},
                                 indent + "  ")
            else:
                yield f"{indent}- {item}"


def run_query_command(args: argparse.Namespace) -> int:
    envelope = {"schema": CLI_SCHEMA, "command": "query", "subcommand": args.query_command}
    try:
        result = _result(args)
    except (ArtifactError, OSError, SyntaxError, ValueError) as error:
        if args.json_output:
            print(json.dumps({**envelope, "ok": False, "error": {
                "code": "query_error", "message": str(error), "stage": None, "node_id": None,
            }}, sort_keys=True))
        else:
            print(f"flagmega query {args.query_command}: {error}", file=sys.stderr)
        return 1
    if args.json_output:
        print(json.dumps({**envelope, "ok": True, "result": result}, sort_keys=True))
    elif args.query_command == "schedule" and getattr(args, "output_format", "text") != "text":
        from flagmega.query.schedule_views import (
            render_schedule_mermaid,
            render_schedule_table,
            render_schedule_tree,
        )

        fmt = args.output_format
        if fmt == "table":
            print(render_schedule_table(result))
        elif fmt == "tree":
            print(render_schedule_tree(result))
        else:
            print(render_schedule_mermaid(result))
    else:
        print("\n".join(_text(result)) or "No matching entries.")
    return 0
