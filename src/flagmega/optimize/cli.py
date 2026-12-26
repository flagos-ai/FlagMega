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

from flagmega import lint
from flagmega.optimize import brief as brief_mod
from flagmega.optimize import figures as figures_mod
from flagmega.optimize import gates, generalization_gate, hook, jobs, stage_ir, workflow
from flagmega.optimize import state as state_mod
from flagmega.optimize.commands.analyze import _cmd_analyze
from flagmega.optimize.commands.arguments import _CHECK_EVENTS
from flagmega.optimize.commands.arguments import CHECK_ACTIONS as CHECK_ACTIONS
from flagmega.optimize.commands.arguments import add_parser as add_parser
from flagmega.optimize.commands.common import KERNEL_KINDS as KERNEL_KINDS
from flagmega.optimize.commands.common import OPT_CLI_SCHEMA as OPT_CLI_SCHEMA
from flagmega.optimize.commands.common import VERIFY_TIMEOUT_SECONDS as VERIFY_TIMEOUT_SECONDS
from flagmega.optimize.commands.common import _current_state, _emit, _json_arg, _root, _sha256_file
from flagmega.optimize.commands.common import _verify_artifact as _verify_artifact
from flagmega.optimize.commands.loops import (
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
from flagmega.optimize.commands.measure import _cmd_kernel, _cmd_measure, _cmd_profile
from flagmega.optimize.commands.publication import _cmd_artifact, _cmd_figures, _cmd_report
from flagmega.optimize.commands.tuning import _cmd_tuning
from flagmega.optimize.commands.workers import _cmd_devices, _cmd_dispatch, _cmd_job, _cmd_scale, _cmd_wait
from flagmega.optimize.commands.workspace import (
    _cmd_brief,
    _cmd_init,
    _cmd_start,
    _cmd_status,
    _cmd_worktree,
    _init_root,
)
from flagmega.optimize.errors import (
    ArtifactCheckError,
    EvidenceMissing,
    JobError,
    OptimizeError,
    TaskError,
    exit_code,
)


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
