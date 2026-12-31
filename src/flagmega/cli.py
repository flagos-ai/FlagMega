# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Stable human/agent command-line interface for FlagMega."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from typing import Any

from flagmega.cli_schema import CLI_SCHEMA
from flagmega.errors import (
    ArtifactError,
    CheckpointError,
    CodegenError,
    FlagMegaError,
    IRSchemaError,
    IRVerificationError,
    ReviewRequired,
    RuntimeContractError,
    UnsupportedSelectionError,
)
from flagmega.hosting.commands.analysis import _run_analyze
from flagmega.hosting.commands.artifacts import (
    _handle_artifact_build_hexagon,
    _handle_artifact_export_serve,
    _handle_artifact_precompile_cubins,
    _handle_artifact_publish,
    _handle_artifact_refresh,
    _handle_artifact_run,
    _handle_artifact_verify,
)
from flagmega.hosting.commands.checkpoints import (
    _handle_candidates,
    _handle_diff,
    _handle_inspect,
    _handle_schedule,
    _handle_select,
    _handle_verify,
)
from flagmega.hosting.commands.compile import _handle_compile, _handle_import, _handle_stage
from flagmega.hosting.commands.compile import _import_from_args as _import_from_args
from flagmega.hosting.commands.compile import _rdata_cache_dir as _rdata_cache_dir
from flagmega.hosting.commands.options import _options as _options
from flagmega.hosting.commands.parser import _parser
from flagmega.hosting.commands.response import _json_value
from flagmega.optimize import cli as _optimize_cli
from flagmega.query.command import run_query_command


def _run(args: argparse.Namespace) -> dict[str, Any]:
    command = (args.command, args.artifact_command) if args.command == "artifact" else args.command
    handler = _COMMAND_HANDLERS.get(command)
    if handler is None:
        raise AssertionError(f"Unhandled command {args.command!r}.")
    return handler(args)


_COMMAND_HANDLERS = {
    'verify': _handle_verify,
    'inspect': _handle_inspect,
    'schedule': _handle_schedule,
    'diff': _handle_diff,
    'candidates': _handle_candidates,
    'select': _handle_select,
    'import': _handle_import,
    'stage': _handle_stage,
    'compile': _handle_compile,
    'resume': _handle_compile,
    'replay': _handle_compile,
    'analyze': _run_analyze,
    ('artifact', 'verify'): _handle_artifact_verify,
    ('artifact', 'refresh-codegen'): _handle_artifact_refresh,
    ('artifact', 'run'): _handle_artifact_run,
    ('artifact', 'precompile-cubins'): _handle_artifact_precompile_cubins,
    ('artifact', 'export-serve'): _handle_artifact_export_serve,
    ('artifact', 'build-hexagon'): _handle_artifact_build_hexagon,
    ('artifact', 'publish'): _handle_artifact_publish,
}


def _exit_code(error: BaseException) -> int:
    if isinstance(error, (IRSchemaError, IRVerificationError, CheckpointError)):
        return 10
    if isinstance(error, UnsupportedSelectionError):
        return 20
    if isinstance(error, ReviewRequired):
        return 30
    if isinstance(error, ArtifactError):
        return 50
    if isinstance(error, CodegenError):
        return 40
    if isinstance(error, RuntimeContractError):
        return 60
    if isinstance(error, FlagMegaError):
        return 1
    return 1


def main(argv: Sequence[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    if args.command == "opt":
        return _optimize_cli.main(args)
    if args.command == "query":
        return run_query_command(args)
    if args.command == "lint":
        from flagmega.lint.cli import command as lint_command

        return lint_command.run(args)
    if args.command == "serve":
        from flagmega.serving.transport.server import run_serve_command

        return run_serve_command(args)
    try:
        result = _run(args)
    except Exception as error:
        if isinstance(error, FlagMegaError):
            error_data = error.to_data()
        else:
            error_data = {"code": "internal_error", "message": str(error), "stage": None, "node_id": None}
        result = {"schema": CLI_SCHEMA, "ok": False, "command": args.command, "error": error_data}
        if getattr(args, "json_output", False):
            print(json.dumps(_json_value(result), sort_keys=True))
        else:
            print(f"flagmega: {error_data['code']}: {error_data['message']}", file=sys.stderr)
        return _exit_code(error)
    if getattr(args, "json_output", False):
        print(json.dumps(_json_value(result), sort_keys=True))
    elif (args.command == "analyze" and getattr(args, "subject", None) != "ttgir"
          and getattr(args, "format", "json") == "markdown"):
        print(result["report"])
    else:
        print(json.dumps(_json_value(result), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
