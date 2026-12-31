# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Commands that run jobs and manage device leases."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from flagmega.optimize import state as state_mod
from flagmega.optimize import workers as jobs
from flagmega.optimize import workflow
from flagmega.optimize.cli.common import _root
from flagmega.optimize.core import lease as resources
from flagmega.optimize.core.errors import (
    JobError,
    TaskError,
)
from flagmega.optimize.harness import hook
from flagmega.optimize.model import task as task_mod


def _cmd_scale(args: argparse.Namespace) -> tuple[dict[str, Any], list[str]]:
    state = state_mod.apply_event(
        _root(args),
        {"type": "set_parallel_jobs", "max_parallel_jobs": args.max_parallel_jobs, "reason": args.reason},
    )
    entry = state["budget"]["scaling"][-1]
    limit, reason = entry["max_parallel_jobs"], entry["reason"]
    return {"max_parallel_jobs": limit, "reason": reason}, [f"Set the concurrent job limit to {limit}. {reason}"]


def _cmd_dispatch(args: argparse.Namespace) -> tuple[dict[str, Any], list[str]]:
    root = _root(args)
    prompt = args.prompt
    if prompt == "-":
        prompt = sys.stdin.read()
    if args.prompt_file:
        path = Path(args.prompt_file)
        if not path.is_file():
            raise TaskError(f"prompt file {path} does not exist")
        prompt = path.read_text(encoding="utf-8")

    spec: dict[str, Any] = {
        "kind": args.kind,
        "id": args.job_id or jobs.new_job_id(),
        "label": args.label,
        "cwd": args.worktree,
        "gpu": args.gpu,
        "gpus": args.gpus,
        "timeout_s": args.timeout_s,
        "model": args.model,
        "effort": args.effort,
        "resume_job": args.resume_job,
    }
    driver = jobs.worker_driver_for(args.kind)
    if driver.uses_stdin_prompt:
        if args.argv:
            raise TaskError(f"a {args.kind} job takes --prompt or --prompt-file, not an argv after `--`")
        spec["prompt"] = prompt
    else:
        spec["argv"] = list(args.argv or [])
        if prompt is not None:
            spec["prompt"] = prompt

    if hook.is_active(root, state_mod.load_state(root)):
        jobs.claim_leader(root, force=getattr(args, "takeover", False))
    record = jobs.dispatch(root, spec)
    return (
        {"job": record["id"], "pid": record["pid"], "log": record["log"]},
        [
            f"dispatched {record['id']} ({record['action']}) pid {record['pid']}",
            "next: `flagmega opt wait --any` (blocks until a job ends; do not poll)",
        ],
    )


def _cmd_wait(args: argparse.Namespace) -> tuple[dict[str, Any], list[str]]:
    root = _root(args)
    if args.takeover and hook.is_active(root, state_mod.load_state(root)):
        jobs.claim_leader(root, force=True)
    report = jobs.wait(
        root, ids=args.jobs, any_=args.any, timeout=args.timeout,
        follow_state=args.follow_state, since_revision=args.since_revision,
    )
    if report["timed_out"]:
        if "revision" in report and not report["running"]:
            raise JobError(f"timed out waiting for state after revision {report['revision']}")
        raise JobError("timed out; still running: " + ", ".join(report["running"]))

    if args.with_brief and report["jobs"]:
        return workflow.with_wait_brief(root, report)

    lines = []
    for job in report["jobs"]:
        line = f"job {job['id']}: {job['status']}"
        if job.get("exit_code") is not None:
            line += f" (exit {job['exit_code']})"
        if job.get("error"):
            line += f" — {job['error']}"
        lines.append(line)
        if job.get("result"):
            lines.append(f"  result: {job['result']}")
    if not lines and report.get("state_changed"):
        where = str(report.get("phase"))
        if report.get("stage"):
            where += f" / {report['stage']}"
        lines.append(f"state advanced to revision {report['revision']} ({where})")
    return report, lines or ["no running job to wait for"]


def _cmd_devices(args: argparse.Namespace) -> tuple[dict[str, Any], list[str]]:
    root = Path(args.work_dir) if args.work_dir else task_mod.discover_work_dir(Path.cwd())
    hardware = jobs.task_device(root) if root is not None else {}
    model = str(hardware.get("model") or "")
    detected = (
        resources.detect_devices(vendor=hardware["vendor"]) if hardware.get("vendor")
        else resources.detect_devices()
    )
    devices = [
        {
            **device,
            "free": resources.is_free(device),
            "matches_task": bool(model) and resources.matches_model(device, model),
        }
        for device in detected
    ]
    lines = [
        f"gpu {device['index']}: {device['name']}, {device['memory_mib']:.0f} MiB, "
        f"{'free' if device['free'] else 'leased'}"
        + (" (task device)" if device["matches_task"] else "")
        for device in devices
    ] or ["no GPU detected"]
    return {"devices": devices, "task_device": model or None}, lines


def _cmd_job(args: argparse.Namespace) -> tuple[dict[str, Any], list[str]]:
    root = _root(args)
    if args.job_command == "summary":
        summary = workflow.summarize_job(root, args.job_id)
        return summary, workflow.render_job_summary(summary)
    if args.job_command == "record":
        event: dict[str, Any] = {
            "type": "record_job",
            "job_id": args.job_id,
            "action": args.action,
            "label": args.label,
            "job_file": args.job_file,
            "log": args.log,
            "worktree": args.worktree,
        }
        if args.pid is not None:
            event["pid"] = args.pid
        state_mod.apply_event(root, event)
        return {"job": args.job_id}, [f"job {args.job_id} recorded ({args.action})"]

    if args.job_command == "finish":
        event = {
            "type": "job_finished",
            "job_id": args.job_id,
            "status": args.status,
            "error": args.error,
            "result": args.result,
        }
        if args.exit_code is not None:
            event["exit_code"] = args.exit_code
        state_mod.apply_event(root, event)
        return {"job": args.job_id, "status": args.status}, [f"job {args.job_id}: {args.status}"]

    if args.job_command == "cancel":
        target_id = args.job_id or args.job_id_pos
        if not target_id:
            raise TaskError("pass the job id (`flagmega opt job cancel <job-id>` or `--job-id <job-id>`)")
        if args.job_id and args.job_id_pos and args.job_id != args.job_id_pos:
            raise TaskError("the positional job id and --job-id disagree")
        report = jobs.cancel(root, target_id, reason=args.reason)
        return (
            {"job": target_id, "status": report["status"], "error": report["error"]},
            [f"job {target_id}: cancelled — {report['error']}"],
        )

    raise TaskError(f"unknown job command {args.job_command!r}")
