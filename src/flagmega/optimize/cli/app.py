# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""The ``flagmega opt`` command surface.

Every command is a thin wrapper around one state transition: the state machine
in :mod:`flagmega.optimize.state` decides whether the action is legal, and this
module only marshals arguments and formats the answer.  Text is the default
output because an agent reads it; ``--json`` is for scripts.

Nothing here trusts a caller's claim that can be checked instead: a recorded
artifact is verified by running ``flagmega artifact verify`` and is bound to
the sha256 of its ``artifact.json``, and a measurement's value is derived from
its timing runs.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from flagmega.optimize import gates, workflow
from flagmega.optimize import state as state_mod
from flagmega.optimize.cli.analyze import _cmd_analyze
from flagmega.optimize.cli.arguments import _CHECK_EVENTS
from flagmega.optimize.cli.arguments import CHECK_ACTIONS as CHECK_ACTIONS
from flagmega.optimize.cli.arguments import add_parser as add_parser
from flagmega.optimize.cli.common import KERNEL_KINDS as KERNEL_KINDS
from flagmega.optimize.cli.common import OPT_CLI_SCHEMA as OPT_CLI_SCHEMA
from flagmega.optimize.cli.common import VERIFY_TIMEOUT_SECONDS as VERIFY_TIMEOUT_SECONDS
from flagmega.optimize.cli.common import _current_state, _emit, _json_arg, _root
from flagmega.optimize.cli.common import _verify_artifact as _verify_artifact
from flagmega.optimize.cli.loops import (
    _cmd_block,
    _cmd_finish,
    _cmd_gate,
    _cmd_loop,
    _cmd_plan,
    _cmd_unblock,
    _cmd_verify,
    _cmd_waive,
    _decision,
)
from flagmega.optimize.cli.measure import _cmd_kernel, _cmd_measure, _cmd_profile
from flagmega.optimize.cli.publication import _cmd_artifact, _cmd_figures, _cmd_report
from flagmega.optimize.cli.tuning import _cmd_tuning
from flagmega.optimize.cli.workers import _cmd_devices, _cmd_dispatch, _cmd_job, _cmd_scale, _cmd_wait
from flagmega.optimize.cli.workspace import (
    _cmd_brief,
    _cmd_init,
    _cmd_start,
    _cmd_status,
    _cmd_worktree,
    _init_root,
)
from flagmega.optimize.core.errors import (
    EvidenceMissing,
    JobError,
    OptimizeError,
    TaskError,
    exit_code,
)
from flagmega.optimize.harness import hook
from flagmega.optimize.publishing import figures as figures_mod
from flagmega.optimize.workflow import brief as brief_mod


def _cmd_decide(args: argparse.Namespace) -> tuple[dict[str, Any], list[str]]:
    root = _root(args)
    decision = _decision(_current_state(root))
    # The decision is the moment every number a figure needs is on record, so
    # the tool renders and records them here instead of asking an agent to
    # remember: a loop cannot close without a current figure bundle.
    figures = figures_mod.collect(root)
    lines = [f"outcome: {decision['outcome']}", str(decision.get("rationale") or "")]
    gate = decision.get("gate")
    if isinstance(gate, dict) and gate.get("stage"):
        lines.append(f"gate {gate['stage']}: {'pass' if gate.get('pass') else 'fail'}")
    lines.append(f"figures: {len(figures['figures'])} rendered, dashboard {figures['dashboard']}")
    lines.append(
        f"next: `flagmega opt loop close --outcome {decision['outcome']} --rationale \"<why, with the numbers>\"`"
    )
    return decision, [line for line in lines if line]


def _evidence_refusal(action: str, error: EvidenceMissing) -> tuple[dict[str, Any], list[str]]:
    """A dry run that the evidence gate refuses, with the whole requirement list."""

    lines = [f"refused: {error.boundary} needs evidence the run has not recorded"]
    for item in error.requirements:
        line = f"  {item.subject}: {item.detail}"
        if item.gap:
            line += f" ({item.gap})"
        lines.append(line)
        lines.append(f"    remedy: {item.remedy}")
    return (
        {
            "action": action,
            "accepted": False,
            "boundary": error.boundary,
            "missing": [item.subject for item in error.requirements],
            "requirements": [item.to_data() for item in error.requirements],
        },
        lines,
    )


def _cmd_check(args: argparse.Namespace) -> tuple[dict[str, Any], list[str]]:
    root = _root(args)
    state = _current_state(root)
    payload = _json_arg(args.payload, "--payload") or {}
    action = args.action

    if action == "decide":
        try:
            decision = _decision(state)
        except EvidenceMissing as error:
            return _evidence_refusal(action, error)
        return (
            {
                "action": "decide",
                "accepted": True,
                "outcome": decision["outcome"],
                "rationale": decision["rationale"],
            },
            [f"accepted: decide -> {decision['outcome']}", str(decision["rationale"])],
        )

    if action == "gate":
        stage = payload.get("stage")
        if not isinstance(stage, str):
            raise TaskError('check --action gate needs {"stage": "s0"} in --payload')
        result = gates.evaluate(state, stage)
        accepted = bool(result["pass"])
        return (
            {"action": "gate", "accepted": accepted, "gate": result},
            [f"{'accepted' if accepted else 'refused'}: {result['summary']}"],
        )

    kind = _CHECK_EVENTS.get(action)
    if kind is None:
        raise TaskError(f"unknown action {action!r}")
    try:
        state_mod.transition(state, {**payload, "type": kind})
    except EvidenceMissing as error:
        return _evidence_refusal(action, error)
    return {"action": action, "accepted": True, "missing": [], "requirements": []}, [
        f"accepted: {action}"
    ]


_HANDLERS: dict[str, Callable[[argparse.Namespace], tuple[dict[str, Any], list[str]]]] = {
    "init": _cmd_init,
    "worktree": _cmd_worktree,
    "start": _cmd_start,
    "brief": _cmd_brief,
    "status": _cmd_status,
    "scale": _cmd_scale,
    "dispatch": _cmd_dispatch,
    "wait": _cmd_wait,
    "devices": _cmd_devices,
    "measure": _cmd_measure,
    "profile": _cmd_profile,
    "kernel": _cmd_kernel,
    "analyze": _cmd_analyze,
    "plan": _cmd_plan,
    "loop": _cmd_loop,
    "gate": _cmd_gate,
    "decide": _cmd_decide,
    "block": _cmd_block,
    "unblock": _cmd_unblock,
    "waive": _cmd_waive,
    "verify-measurement": _cmd_verify,
    "job": _cmd_job,
    "finish": _cmd_finish,
    "report": _cmd_report,
    "check": _cmd_check,
    "figures": _cmd_figures,
    "artifact": _cmd_artifact,
    "tuning": _cmd_tuning,
    "schema": workflow.run_schema,
    "validate": workflow.run_validate,
    "context-pack": workflow.run_context,
    "eval": workflow.run_evaluation,
}


#: Commands that change the run and so end with the brief's next action,
#: unless they already print a command-specific one.
_NEXT_AFTER = frozenset(
    {
        "measure",
        "profile",
        "kernel",
        "analyze",
        "plan",
        "loop",
        "waive",
        "verify-measurement",
        "job",
        "wait",
        "artifact",
    }
)


def _has_next(lines: list[str]) -> bool:
    return any(line.startswith("next: ") or "; next: " in line for line in lines)


def run(args: argparse.Namespace) -> tuple[dict[str, Any], list[str]]:
    handler = _HANDLERS.get(args.opt_command)
    if handler is None:
        raise TaskError(f"unknown command {args.opt_command!r}")
    subcommand = getattr(args, f"{args.opt_command}_command", None)
    if os.environ.get("FLAGMEGA_JOB_ID", "").strip() and not hook.worker_command_allowed(
        args.opt_command, subcommand
    ):
        if args.opt_command == "init":
            work = _init_root(args)
        elif (args.opt_command, subcommand) == ("figures", "render") and not args.work_dir:
            # A standalone bundle has no work directory. Ignore the shell's run and project pointer.
            source = Path(args.source).expanduser().resolve()
            work = next((parent for parent in source.parents if hook._has_task(parent)), None)
        else:
            try:
                work = _root(args)
            except TaskError:
                work = Path.cwd() if args.opt_command == "brief" else None
        if work is not None:
            worker_job = hook.active_worker_job(work) or hook.active_worker_job(work, state_mod.load_state(work))
            if worker_job:
                raise JobError(hook.worker_command_error(args.opt_command, worker_job))
    data, lines = handler(args)
    if args.opt_command in _NEXT_AFTER and subcommand != "summary" and not _has_next(lines):
        state = state_mod.load_state(_root(args))
        if state is not None:
            action = brief_mod.next_action(state)
            lines = [*lines, "next: " + action]
            data = {**data, "next": action}
    return data, lines


def main(args: argparse.Namespace) -> int:
    try:
        data, lines = run(args)
    except OptimizeError as error:
        if getattr(args, "json_output", False):
            print(
                json.dumps(
                    {"schema": OPT_CLI_SCHEMA, "ok": False, "error": error.to_data()},
                    indent=2,
                    sort_keys=True,
                )
            )
        else:
            print(f"flagmega opt: {error.code}: {error}", file=sys.stderr)
        return exit_code(error)

    _emit(args, data, lines)
    if args.opt_command == "eval":
        return data["exit_code"]
    if data.get("pass") is False or data.get("accepted") is False:
        return 1
    return 0
