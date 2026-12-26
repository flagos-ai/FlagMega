# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Register optimization command arguments."""

from __future__ import annotations

import argparse

from flagmega.optimize import workflow
from flagmega.optimize.commands.arguments_evidence import _register_evidence_arguments
from flagmega.optimize.commands.arguments_loop import _register_loop_arguments
from flagmega.optimize.commands.arguments_publication import _register_publication_arguments
from flagmega.optimize.commands.arguments_workspace import _register_workspace_arguments

CHECK_ACTIONS = (
    "measure",
    "profile",
    "kernel-trace",
    "plan",
    "replan",
    "start",
    "start-stage1",
    "attempt",
    "advance",
    "artifact",
    "close",
    "block",
    "unblock",
    "waive",
    "verify-measurement",
    "job-record",
    "job-finish",
    "finish",
    "report",
    "decide",
    "gate",
)


_CHECK_EVENTS = {
    "measure": "record_measurement",
    "profile": "record_profile",
    "plan": "record_plan",
    "replan": "replan",
    "start": "start_loop",
    "start-stage1": "start_stage1",
    "attempt": "start_attempt",
    "advance": "advance_stage",
    "artifact": "record_artifact",
    "close": "close_loop",
    "block": "block",
    "unblock": "unblock",
    "waive": "waive_gate",
    "verify-measurement": "verify_measurement",
    "job-record": "record_job",
    "job-finish": "job_finished",
    "finish": "finish",
    "report": "record_report",
    "kernel-trace": "record_kernel_trace",
}


def _json_option(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--json", action="store_true", dest="json_output")


def add_parser(parser: argparse.ArgumentParser) -> None:
    """Register the ``opt`` subcommands on ``parser``."""

    subparsers = parser.add_subparsers(dest="opt_command", required=True)
    workflow.add_parsers(subparsers, _json_option)

    _register_workspace_arguments(subparsers)
    _register_evidence_arguments(subparsers)
    _register_loop_arguments(subparsers)
    _register_publication_arguments(subparsers)
    check = subparsers.add_parser("check", help="Dry-run an action without recording it")
    check.add_argument("--work-dir")
    check.add_argument("--action", required=True, choices=CHECK_ACTIONS)
    check.add_argument("--payload", help="JSON event payload (`@file` reads a file)")
    _json_option(check)
