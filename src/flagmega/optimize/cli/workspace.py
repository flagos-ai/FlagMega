# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Task setup, workspace discovery, and status commands."""

from __future__ import annotations

import argparse
import os
import shlex
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from flagmega.optimize import gates
from flagmega.optimize import state as state_mod
from flagmega.optimize import workers as jobs
from flagmega.optimize.cli.common import _json_arg, _root
from flagmega.optimize.harness import hook
from flagmega.optimize.model import task as task_mod
from flagmega.optimize.workflow import brief as brief_mod


def _init_root(args: argparse.Namespace) -> Path:
    return Path(args.work_dir or os.environ.get(hook.WORK_ENV, "").strip() or ".")


def _cmd_init(args: argparse.Namespace) -> tuple[dict[str, Any], list[str]]:
    root = _init_root(args)
    answers = _json_arg(args.answers, "--answers")
    run = task_mod.optimize_dir(root)
    task_mod.prepare_local_layout(root, run)
    path = run / task_mod.TASK_FILE

    written = False
    if args.force or not path.is_file():
        task_mod.write_draft(root, answers=answers, force=args.force)
        written = True
    elif answers is not None:
        task_mod.apply_answers(root, answers)

    data: dict[str, Any] = {"draft": str(path), "written": written, "frozen": None}
    lines = [f"draft: {path}"]
    if args.apply:
        task = state_mod.freeze_contract(root)
        digest = task_mod.task_sha256(task)
        data["frozen"] = digest
        lines.append(f"frozen: {task_mod.frozen_path(root)}")
        lines.append(f"sha256: {digest}")
        lines.append(
            "next: `flagmega opt measure --kind baseline --run <v> --run <v> "
            "--artifact-sha256 <sha256 of artifact.json>`"
        )
    else:
        unresolved = task_mod.unresolved_paths(task_mod.read_draft(root))
        data["unresolved"] = unresolved
        if unresolved:
            lines.append("ask the user for: " + ", ".join(unresolved))
        lines.append("next: fill every ASK value, then `flagmega opt init --apply`")
    return data, lines


def _layout_root(args: argparse.Namespace) -> Path:
    return Path(args.work_dir or os.environ.get(hook.WORK_ENV, "").strip()
                or task_mod.discover_work_dir() or Path.cwd())


def _cmd_worktree(args: argparse.Namespace) -> tuple[dict[str, Any], list[str]]:
    root = _layout_root(args)
    slots = args.slots
    if slots is None:
        state = state_mod.load_state(root)
        if state is None and task_mod.frozen_path(root).is_file():
            state = {"policy": task_mod.load_frozen(root)["budgets"]}
        slots = gates.policy_of(state or {})["max_parallel_jobs"]
    prepared = jobs.prepare_worktrees(root, slots, sync_dirty=args.sync_dirty)
    return {"slots": prepared}, [f"--worktree {shlex.quote(slot['work_dir'])}" for slot in prepared]


def _cmd_start(args: argparse.Namespace) -> tuple[dict[str, Any], list[str]]:
    root = _root(args)
    state = state_mod.apply_event(root, {"type": "start_stage1"})
    gate = state["gates"]["s0"]
    return (
        {"phase": state["phase"], "gate": gate},
        [gate["summary"], "stage 1 started; next: " + brief_mod.next_action(state)],
    )


def _cmd_brief(args: argparse.Namespace) -> tuple[dict[str, Any], list[str]]:
    root = Path(args.work_dir) if args.work_dir else task_mod.discover_work_dir(Path.cwd()) or Path.cwd()
    report = brief_mod.build(root)
    if args.hook and not report.get("active"):
        return {}, []
    if report.get("active") and hook.is_active(root, state_mod.load_state(root)):
        leader = jobs.claim_leader(root, force=args.takeover)
        if leader["live"] and not leader["self"]:
            report["leader"] = leader
    return report, brief_mod.render(report).splitlines()


def _measurement_row(item: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "id": item.get("id"),
        "kind": item.get("kind"),
        "kernel": item.get("kernel"),
        "value": item.get("value"),
        "unit": item.get("unit"),
        "metric": item.get("metric"),
        "direction": item.get("direction"),
        "boundary": item.get("boundary"),
        "hardware": item.get("hardware"),
        "precision": item.get("precision"),
        "workload": item.get("workload"),
        "software": item.get("software"),
        "numerics": item.get("numerics"),
        "status": item.get("status"),
        "statistic": item.get("statistic"),
        "runs": list(item.get("runs") or []),
        "job": item.get("job"),
        "loop": item.get("loop"),
        "attempt": item.get("attempt"),
        "artifact_sha256": item.get("artifact_sha256"),
        "note": item.get("note"),
    }


def _cmd_status(args: argparse.Namespace) -> tuple[dict[str, Any], list[str]]:
    root = _root(args)
    state = state_mod.load_state(root)
    if state is None:
        task = task_mod.load_frozen(root)
        return (
            {"active": False, "task": task.get("task"),
             **({"leader": jobs.leader_info(root)} if args.json_output else {})},
            ["no run state yet; next: dispatch the baseline benchmark, then "
             "`flagmega opt measure --kind baseline --run <v> --run <v> "
             "--artifact-sha256 <sha256 of artifact.json> --job <job id>`"],
        )

    gate_states = {
        stage: bool(gate.get("pass")) for stage, gate in sorted((state.get("gates") or {}).items())
    }
    waived = {
        stage: [str(grant.get("check")) for grant in gates.waiver_grants(state, stage)]
        for stage in gates.WAIVABLE_GATES
        if gates.waiver_grants(state, stage)
    }
    measurements: list[dict[str, Any]] = []
    for kind in ("baseline", "sota_e2e"):
        item = (state.get("measurements") or {}).get(kind)
        if isinstance(item, Mapping):
            measurements.append(_measurement_row(item))
    for item in (state.get("measurements") or {}).get("candidates") or []:
        if isinstance(item, Mapping):
            measurements.append(_measurement_row(item))
    kernel_records = dict(state.get("kernel_archive") or {})
    kernel_records.update(state.get("kernels") or {})
    for record in kernel_records.values():
        sota = record.get("sota")
        if isinstance(sota, Mapping):
            measurements.append(_measurement_row(sota))
        for item in record.get("results") or []:
            if isinstance(item, Mapping):
                measurements.append(_measurement_row(item))
    data = {
        "active": True,
        "revision": state.get("revision"),
        "task": state.get("task"),
        "phase": state.get("phase"),
        "stage": state.get("stage"),
        "loop": (state.get("loop") or {}).get("id"),
        "budget": state.get("budget"),
        "gates": gate_states,
        "waivers": waived,
        "history": len(state.get("history") or []),
        "measurements": measurements,
        "stop_reason": state.get("stop_reason"),
        "stop_kind": state.get("stop_kind"),
        "verdict": gates.verdict(state),
        "report": state.get("report"),
    }
    if args.json_output:
        data["leader"] = jobs.leader_info(root)
    lines = [f"task {state.get('task')} revision {state.get('revision')}"]
    where = str(state.get("phase"))
    if state.get("stage"):
        where += f" / {state['stage']}"
    lines.append(f"phase {where}")
    loop = state.get("loop")
    if isinstance(loop, dict):
        lines.append(f"loop {loop.get('id')} ({loop.get('phase')}) started {loop.get('started_at')}")
    budget = state.get("budget") or {}
    lines.append(
        f"budget: {budget.get('big_loops', 0)} big loops, "
        f"{budget.get('no_gain_rounds', 0)} no-gain rounds, "
        f"{float(budget.get('paused_hours', 0.0) or 0.0):.1f}h paused"
    )
    if gate_states:
        lines.append("gates: " + ", ".join(f"{name}={'pass' if ok else 'fail'}" for name, ok in gate_states.items()))
    for stage, checks in waived.items():
        lines.append(f"waived {stage}: {', '.join(checks)}")
    if data["history"]:
        lines.append(f"history: {data['history']} closed loop(s)")
    if data["stop_reason"]:
        lines.append(f"stop: {data['stop_reason']} (verdict {data['verdict']})")
    return data, lines
