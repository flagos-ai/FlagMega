# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Optimization loop and decision commands."""

from __future__ import annotations

import argparse
from collections.abc import Mapping
from typing import Any

from flagmega.optimize import gates
from flagmega.optimize import state as state_mod
from flagmega.optimize.cli.common import _current_state, _json_arg, _root
from flagmega.optimize.core.errors import (
    TaskError,
)
from flagmega.optimize.state import requirements as evidence_mod
from flagmega.optimize.workflow import brief as brief_mod


def _cmd_plan(args: argparse.Namespace) -> tuple[dict[str, Any], list[str]]:
    root = _root(args)
    plan = _json_arg(args.file, "--file")
    if plan is None:
        raise TaskError("--file is required")
    state = state_mod.apply_event(root, {"type": "record_plan", "plan": plan})
    kernels = state["plan"]["kernels"]
    lines = [f"plan recorded with {len(kernels)} kernel(s): {', '.join(kernels)}"]
    for row in gates.kernel_rows(state):
        lines.append(f"  {row['id']}: {row['status']} — {row['detail']}")
    return {"kernels": kernels, "rows": gates.kernel_rows(state)}, lines


def _cmd_loop(args: argparse.Namespace) -> tuple[dict[str, Any], list[str]]:
    from flagmega.optimize.cli.publication import _record_artifact

    root = _root(args)
    command = args.loop_command

    if command == "start":
        state = state_mod.apply_event(root, {"type": "start_loop"})
        loop = state["loop"]
        return (
            {"loop": loop["id"], "phase": state["phase"], "stage": state["stage"]},
            [f"loop {loop['id']} started in {state['phase']}; stage {state['stage']}"],
        )

    if command == "attempt":
        state = state_mod.apply_event(root, {"type": "start_attempt", "kernel": args.kernel})
        record = state["kernels"][args.kernel]
        limit = gates.policy_of(state)["max_attempts_per_kernel"]
        return (
            {"kernel": args.kernel, "attempts": record["attempts"], "limit": limit},
            [f"kernel {args.kernel}: attempt {record['attempts']} of {limit}"],
        )

    if command == "replan":
        state = state_mod.apply_event(root, {"type": "replan", "reason": args.reason})
        return {"stage": state["stage"]}, [f"stage {state['stage']}; record a new plan with `flagmega opt plan`"]

    if command == "advance":
        state = state_mod.apply_event(root, {"type": "advance_stage", "to": args.to})
        return {"stage": state["stage"]}, [f"stage {state['stage']}"]

    if command == "artifact":
        return _record_artifact(root, args)

    if command == "close":
        state = state_mod.apply_event(
            root,
            {"type": "close_loop", "outcome": args.outcome, "rationale": args.rationale},
        )
        line = f"loop closed: {args.outcome}; phase {state['phase']}"
        if state.get("stop_reason"):
            line += f"; stop reason {state['stop_reason']}"
        return (
            {
                "phase": state["phase"],
                "outcome": args.outcome,
                "stop_reason": state.get("stop_reason"),
                "stop_kind": state.get("stop_kind"),
            },
            [line, "next: " + brief_mod.next_action(state)],
        )

    raise TaskError(f"unknown loop command {command!r}")


def _cmd_gate(args: argparse.Namespace) -> tuple[dict[str, Any], list[str]]:
    root = _root(args)
    if args.record:
        state = state_mod.apply_event(root, {"type": "record_gate", "stage": args.stage})
        result = state["diagnostics"][args.stage]
    else:
        result = gates.evaluate(_current_state(root), args.stage)

    lines = [result["summary"]]
    for check in result.get("checks") or []:
        if not check.get("ok"):
            tag = "info" if check.get("informational") else "FAIL"
            lines.append(f"  {tag} {check.get('id')}: {check.get('detail')}")
    lines.append(f"gate {args.stage}: {'pass' if result['pass'] else 'fail'}")
    return result, lines


def _decision(state: Mapping[str, Any]) -> dict[str, Any]:
    """The loop's decision, gated on its evidence when the loop reached DECIDE."""

    if state.get("stage") == "DECIDE":
        evidence_mod.require("decide the loop", evidence_mod.for_decide(state))
    return gates.decide(state)


def _cmd_block(args: argparse.Namespace) -> tuple[dict[str, Any], list[str]]:
    root = _root(args)
    state = state_mod.apply_event(
        root,
        {
            "type": "block",
            "question": args.question,
            "options": args.options,
            "detail": args.detail,
        },
    )
    question = state["questions"][-1]
    return (
        {"question": question["id"], "phase": state["phase"]},
        [
            f"blocked: question {question['id']} recorded; the clock is paused",
            args.question,
            "next: ask the user, then `flagmega opt unblock --answer \"...\"`",
        ],
    )


def _cmd_unblock(args: argparse.Namespace) -> tuple[dict[str, Any], list[str]]:
    root = _root(args)
    event: dict[str, Any] = {"type": "unblock", "answer": args.answer}
    if args.restart_loop is not None:
        event["restart_loop"] = args.restart_loop
    if args.stage1_extra_hours is not None:
        event["stage1_extra_hours"] = args.stage1_extra_hours
    if args.stage2_extra_hours is not None:
        event["stage2_extra_hours"] = args.stage2_extra_hours
    if args.waive_checks:
        waiver: dict[str, Any] = {"checks": args.waive_checks, "reason": args.waive_reason or args.answer}
        if args.waive_gate:
            waiver["gate"] = args.waive_gate
        event["waive"] = waiver
    elif args.waive_gate or args.waive_reason:
        raise TaskError("--waive-gate and --waive-reason need at least one --waive-check")
    if args.waive_traces:
        event["waive_traces"] = {
            "kernels": list(args.waive_traces),
            "reason": args.waive_reason or args.answer,
        }
    if args.waive_finding:
        waivers: dict[str, str] = {}
        for item in args.waive_finding:
            fingerprint, separator, reason = str(item).partition("=")
            fingerprint = fingerprint.strip()
            reason = reason.strip()
            if not separator or not fingerprint or not reason:
                raise TaskError(
                    '--waive-finding wants FINGERPRINT=REASON, for example '
                    '--waive-finding 3f2a...="the rule does not apply to this artifact"'
                )
            waivers[fingerprint] = reason
        event["waive_findings"] = waivers
    state = state_mod.apply_event(root, event)
    return (
        {"phase": state["phase"], "stage": state["stage"]},
        [
            f"resumed in {state['phase']}" + (f" / {state['stage']}" if state.get("stage") else ""),
            "next: " + brief_mod.next_action(state),
        ],
    )


def _cmd_waive(args: argparse.Namespace) -> tuple[dict[str, Any], list[str]]:
    root = _root(args)
    event: dict[str, Any] = {"type": "waive_gate", "checks": args.checks, "reason": args.reason}
    if args.gate:
        event["gate"] = args.gate
    state = state_mod.apply_event(root, event)
    stage = args.gate or str((state.get("blocked_from") or {}).get("phase") or "").lower()
    granted = [str(grant.get("check")) for grant in gates.waiver_grants(state, stage)]
    return (
        {"gate": stage, "checks": granted},
        [f"waived {stage}: {', '.join(granted)}", f"reason: {args.reason}"],
    )


def _cmd_verify(args: argparse.Namespace) -> tuple[dict[str, Any], list[str]]:
    root = _root(args)
    state_mod.apply_event(
        root,
        {
            "type": "verify_measurement",
            "id": args.id,
            "status": args.status,
            "note": args.note,
            "verified_by": args.verified_by,
        },
    )
    return (
        {"id": args.id, "status": args.status},
        [f"{args.id}: {args.status}" + (f" — {args.note}" if args.note else "")],
    )


def _cmd_finish(args: argparse.Namespace) -> tuple[dict[str, Any], list[str]]:
    root = _root(args)
    state = state_mod.apply_event(root, {"type": "finish", "reason": args.reason})
    return {"phase": state["phase"], "stop_reason": state["stop_reason"], "stop_kind": state["stop_kind"]}, [
        f"run stopped by the user: {args.reason}",
        "next: `flagmega opt report --file <path>`",
    ]
