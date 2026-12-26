# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Detached job execution for the optimization workflow.

The orchestrator never blocks inside a model turn.  A dispatch starts a
detached worker (``python -m flagmega.optimize.jobs exec-job``) that leases its
cards, runs the real command in its own process group, writes ``done.json``,
and records the ``job_finished`` event.  ``wait`` is the one blocking call a
model may make; it also notices workers that died without a result.
By default, a dispatched Codex job is unsandboxed and runs with the worker's access.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from collections.abc import Mapping, Sequence
from contextlib import suppress
from pathlib import Path
from typing import Any

from flagmega.optimize import clock, resources
from flagmega.optimize import state as state_mod
from flagmega.optimize import task as task_mod
from flagmega.optimize.errors import JobError, OptimizeError, ResourceError, StateError, TaskError
from flagmega.optimize.workers.checkouts import prepare_worktrees as prepare_worktrees
from flagmega.optimize.workers.checkouts import worker_environment as worker_environment
from flagmega.optimize.workers.execute import exec_job as exec_job
from flagmega.optimize.workers.prepare import prepare as prepare
from flagmega.optimize.workers.records import _TERMINAL, _file_lock
from flagmega.optimize.workers.records import ACTIONS as ACTIONS
from flagmega.optimize.workers.records import DEFAULT_EFFORT as DEFAULT_EFFORT
from flagmega.optimize.workers.records import DEFAULT_MODEL as DEFAULT_MODEL
from flagmega.optimize.workers.records import DEFAULT_SANDBOX as DEFAULT_SANDBOX
from flagmega.optimize.workers.records import DONE_SCHEMA as DONE_SCHEMA
from flagmega.optimize.workers.records import JOB_SCHEMA as JOB_SCHEMA
from flagmega.optimize.workers.records import JOBS_DIR as JOBS_DIR
from flagmega.optimize.workers.records import KILL_GRACE_SECONDS as KILL_GRACE_SECONDS
from flagmega.optimize.workers.records import LEASE_WAIT_SECONDS as LEASE_WAIT_SECONDS
from flagmega.optimize.workers.records import UNLAUNCHED_GRACE_SECONDS as UNLAUNCHED_GRACE_SECONDS
from flagmega.optimize.workers.records import _read_int as _read_int
from flagmega.optimize.workers.records import _read_json as _read_json
from flagmega.optimize.workers.records import _thread_from_event as _thread_from_event
from flagmega.optimize.workers.records import _write_json as _write_json
from flagmega.optimize.workers.records import alive as alive
from flagmega.optimize.workers.records import child_pid_path as child_pid_path
from flagmega.optimize.workers.records import claim_leader as claim_leader
from flagmega.optimize.workers.records import codex_binary as codex_binary
from flagmega.optimize.workers.records import codex_thread_id as codex_thread_id
from flagmega.optimize.workers.records import done_path as done_path
from flagmega.optimize.workers.records import job_dir as job_dir
from flagmega.optimize.workers.records import jobs_root as jobs_root
from flagmega.optimize.workers.records import leader_info as leader_info
from flagmega.optimize.workers.records import local_cache_dir as local_cache_dir
from flagmega.optimize.workers.records import log_records as log_records
from flagmega.optimize.workers.records import new_job_id as new_job_id
from flagmega.optimize.workers.records import pid_path as pid_path
from flagmega.optimize.workers.records import session_pid as session_pid
from flagmega.optimize.workers.records import start_ticks as start_ticks
from flagmega.optimize.workers.records import valid_job_id as valid_job_id
from flagmega.optimize.workers.wait import cancel as cancel
from flagmega.optimize.workers.wait import reconcile as reconcile
from flagmega.optimize.workers.wait import wait as wait
from flagmega.optimize.workers.wait import waiters_dir as waiters_dir


def launch(work_dir: str | Path, job_id: str) -> int:
    """Start the detached worker for a prepared job and return its pid.

    A launch failure is recorded as a failed job, so a job is never left
    ``running`` without a process behind it.
    """

    work = Path(work_dir).resolve()
    directory = job_dir(work, job_id)
    if _read_json(directory / "command.json") is None:
        raise JobError(f"job {job_id!r} has no command.json")
    with _file_lock(directory / ".lifecycle.lock"):
        if (done := read_done(work, job_id)) is not None and done["status"] == "cancelled":
            raise StateError(f"job {job_id!r} already ended as cancelled")
        return _launch_worker(work, job_id, directory)


def _launch_worker(work: Path, job_id: str, directory: Path) -> int:
    try:
        with (directory / "log.txt").open("ab") as log:
            process = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "flagmega.optimize.jobs",
                    "exec-job",
                    "--work-dir",
                    str(work),
                    "--job-id",
                    job_id,
                ],
                cwd=str(work),
                env=worker_environment(),
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                close_fds=True,
            )
    except OSError as error:
        _ingest(
            work,
            job_id,
            {"status": "failed", "error": f"cannot launch the worker: {error}"},
        )
        raise JobError(f"cannot launch job {job_id!r}: {error}") from error
    pid_path(work, job_id).write_text(f"{process.pid}\n", encoding="utf-8")
    # The worker may already have finished and recorded the job.
    with suppress(OptimizeError):
        state_mod.apply_event(
            work,
            {
                "type": "job_launched",
                "job_id": job_id,
                "pid": process.pid,
                "start_ticks": start_ticks(process.pid),
            },
        )
    return process.pid


def spawn(work_dir: str | Path, **kwargs: Any) -> str:
    """Prepare and launch a job; return its id."""

    job_id = prepare(work_dir, **kwargs)
    launch(work_dir, job_id)
    return job_id


def task_device(work_dir: str | Path) -> Mapping[str, Any]:
    """Return the device from the frozen task or its state snapshot."""
    state = state_mod.load_state(work_dir)
    device = ((state or {}).get("policy") or {}).get("device") or {}
    if not device:
        try:
            device = task_mod.load_frozen(work_dir).get("device") or {}
        except TaskError:
            device = {}
    return device


def dispatch(work_dir: str | Path, spec: Mapping[str, Any], *, resume_job: str | None = None) -> dict[str, Any]:
    """Prepare and launch a job from a mapping; return its recorded job."""

    action = str(spec.get("kind") or spec.get("action") or "codex")
    if action not in ACTIONS:
        raise TaskError(f"unknown job kind {action!r}; use one of {', '.join(ACTIONS)}")

    task_hardware = task_device(work_dir)
    model = str(task_hardware.get("model") or "")
    vendor = task_hardware.get("vendor")
    selection = spec.get("gpu")
    count = int(spec.get("gpus") or 0)
    explicit: list[dict[str, Any]] = []
    gpu_count = 0
    if selection == "auto":
        gpu_count = max(count, 1)
        # Fail fast when the host can never satisfy the request; the worker
        # still waits for the cards to become free.
        detected = resources.detect_devices(vendor=vendor)
        matching = [device for device in detected if resources.matches_model(device, model)]
        if not matching:
            raise ResourceError(f"no detected GPU matches the task device {model!r}")
        if gpu_count > len(matching):
            raise ResourceError(
                f"the job needs {gpu_count} GPU(s) but only {len(matching)} match {model!r}"
            )
    elif selection not in (None, ""):
        try:
            index = int(str(selection))
        except ValueError as error:
            raise TaskError(f"--gpu must be an index or 'auto', not {selection!r}") from error
        devices = {device["index"]: device for device in resources.detect_devices(vendor=vendor)}
        if index not in devices:
            raise ResourceError(f"GPU {index} is not present")
        if not resources.matches_model(devices[index], model):
            raise ResourceError(
                f"GPU {index} is a {devices[index]['name']!r}, not the task device {model!r}"
            )
        explicit = [resources.as_device(devices[index])]
    elif count:
        raise TaskError("--gpus needs --gpu auto")

    options: dict[str, Any] = {
        "action": action,
        "label": str(spec.get("label") or ""),
        "prompt": str(spec.get("prompt") or ""),
        "argv": [str(part) for part in (spec.get("argv") or [])],
        "worktree": spec.get("cwd") or spec.get("worktree"),
        "gpus": explicit,
        "gpu_count": gpu_count,
        "gpu_model": model,
        "timeout": spec.get("timeout_s"),
        "job_id": spec.get("id"),
        "resume_job": resume_job if resume_job is not None else spec.get("resume_job"),
    }
    if spec.get("model"):
        options["model"] = str(spec["model"])
    if spec.get("effort"):
        options["effort"] = str(spec["effort"])

    job_id = prepare(work_dir, **options)
    pid = launch(work_dir, job_id)
    state = state_mod.load_state(work_dir)
    record = dict((state or {}).get("jobs", {}).get(job_id) or {})
    record.setdefault("id", job_id)
    record["pid"] = pid
    record.setdefault("log", str(job_dir(work_dir, job_id) / "log.txt"))
    return record


def read_done(work_dir: str | Path, job_id: str) -> dict[str, Any] | None:
    document = _read_json(done_path(work_dir, job_id))
    if document is None or document.get("schema") != DONE_SCHEMA:
        return None
    if document.get("job_id") != job_id or document.get("status") not in _TERMINAL:
        return None
    return document


def _ingest(work_dir: str | Path, job_id: str, done: Mapping[str, Any]) -> bool:
    event: dict[str, Any] = {
        "type": "job_finished",
        "job_id": job_id,
        "status": str(done.get("status") or "failed"),
        "exit_code": done.get("exit_code"),
        "error": str(done.get("error") or ""),
        "result": str(done.get("result") or ""),
        "finished_at": str(done.get("finished_at") or clock.utcnow()),
    }
    if done.get("gpus"):
        event["gpus"] = [dict(item) for item in done["gpus"]]
    try:
        state_mod.apply_event(work_dir, event)
    except OptimizeError:
        return False
    return True


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="flagmega.optimize.jobs")
    subparsers = parser.add_subparsers(dest="command", required=True)
    run = subparsers.add_parser("exec-job")
    run.add_argument("--work-dir", required=True)
    run.add_argument("--job-id", required=True)
    args = parser.parse_args(argv)
    if args.command == "exec-job":
        exec_job(args.work_dir, args.job_id)
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
