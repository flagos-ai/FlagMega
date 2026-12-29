# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Reconcile detached workers and wait for terminal results."""

from __future__ import annotations

import contextlib
import json
import os
import re
import secrets
import time
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

from flagmega.optimize import state as state_mod
from flagmega.optimize.core import clock
from flagmega.optimize.core import workspace as hook
from flagmega.optimize.core.errors import JobError, StateError
from flagmega.optimize.workers.drivers import worker_driver_for
from flagmega.optimize.workers.records import (
    _TERMINAL,
    DONE_SCHEMA,
    KILL_GRACE_SECONDS,
    UNLAUNCHED_GRACE_SECONDS,
    _file_lock,
    _kill_group,
    _read_int,
    _write_json,
    alive,
    child_pid_path,
    done_path,
    job_dir,
    jobs_root,
    pid_path,
)


def _job_record(work: Path, job_id: str) -> Mapping[str, Any]:
    record = ((state_mod.load_state(work) or {}).get("jobs") or {}).get(job_id)
    if record is None:
        raise JobError(f"job {job_id!r} does not exist")
    if record.get("status") in _TERMINAL:
        raise StateError(f"job {job_id!r} already ended as {record['status']}")
    return record


def _workload_alive(pid: int, worker_pid: int, pid_file: Path) -> bool:
    ticks = _read_int(pid_file.with_suffix(".start"))
    if ticks is not None:
        return alive(pid, ticks)
    # Older workers only publish the pid. Confirm that it is still their child.
    try:
        status = Path(f"/proc/{pid}/status").read_text(encoding="utf-8")
    except OSError:
        return False
    return bool(re.search(rf"^PPid:\s+{worker_pid}$", status, re.MULTILINE)) and alive(pid)


def cancel(
    work_dir: str | Path,
    job_id: str,
    *,
    reason: str = "cancelled by orchestrator",
    grace: float = KILL_GRACE_SECONDS,
) -> dict[str, Any]:
    """Cancel a job and release the processes holding its GPU leases."""

    from flagmega.optimize.workers.records import _ingest, read_done

    work = Path(work_dir).resolve()
    _job_record(work, job_id)
    with _file_lock(job_dir(work, job_id) / ".lifecycle.lock"):
        record = _job_record(work, job_id)
        done = read_done(work, job_id)
        if done is not None and done["status"] != "cancelled":
            _ingest(work, job_id, done)
            raise StateError(f"job {job_id!r} already ended as {done['status']}")

        pid = record.get("pid")
        worker_pid = pid if isinstance(pid, int) else _read_int(pid_path(work, job_id))
        ticks = record.get("start_ticks")
        ticks = ticks if isinstance(ticks, int) else None
        worker_alive = worker_pid is not None and alive(worker_pid, ticks)
        child_file = child_pid_path(work, job_id)
        child_pid = _read_int(child_file)
        if done is None:
            done = {
                "schema": DONE_SCHEMA,
                "job_id": job_id,
                "action": str(record.get("action") or "command"),
                "status": "cancelled",
                "exit_code": None,
                "error": str(reason or "cancelled by orchestrator"),
                "result": "",
                "result_ok": None,
                "gpus": record.get("gpus") or [],
                "started_at": str(record.get("started_at") or clock.utcnow()),
                "finished_at": clock.utcnow(),
            }
            worker_driver_for(str(done.get("action") or "command")).on_complete_record(job_dir(work, job_id), done)
            _write_json(done_path(work, job_id), done)

    if worker_alive and worker_pid is not None:
        if child_pid is not None and _workload_alive(child_pid, worker_pid, child_file):
            _kill_group(child_pid, grace=grace)
        deadline = time.monotonic() + min(grace, 2.0)
        while alive(worker_pid, ticks) and time.monotonic() < deadline:
            time.sleep(0.05)
        if alive(worker_pid, ticks):
            _kill_group(worker_pid, grace=1.0)
            deadline = time.monotonic() + 1.0
            while alive(worker_pid, ticks) and time.monotonic() < deadline:
                time.sleep(0.05)

    _ingest(work, job_id, done)
    final = (state_mod.load_state(work) or {}).get("jobs") or {}
    return _report(job_id, final[job_id])


def _worker_gone(work_dir: Path, job_id: str, record: Mapping[str, Any]) -> str | None:
    """Why a ``running`` job has no live worker, or ``None`` while it may still run."""

    pid = record.get("pid")
    ticks = record.get("start_ticks")
    if not isinstance(pid, int):
        pid = _read_int(pid_path(work_dir, job_id))
        ticks = None
    if pid is None:
        age = clock.hours_between(str(record.get("started_at") or ""), clock.utcnow()) * 3600.0
        if age > UNLAUNCHED_GRACE_SECONDS:
            return "the worker was never launched"
        return None
    if alive(pid, ticks if isinstance(ticks, int) else None):
        return None
    return "worker exited without recording a result"


def reconcile(work_dir: str | Path, ids: Sequence[str] | None = None) -> list[str]:
    """Bring ``running`` jobs in line with their workers; return the ids that ended.

    A ``done.json`` is ingested; a job whose worker died is failed and its
    orphaned workload group is killed so the lease is released.
    """

    from flagmega.optimize.workers.records import _ingest, read_done

    work = Path(work_dir).resolve()
    state = state_mod.load_state(work)
    if state is None:
        return []
    wanted = set(ids) if ids is not None else None
    ended: list[str] = []
    for job_id, record in sorted((state.get("jobs") or {}).items()):
        if record.get("status") != "running":
            continue
        if wanted is not None and job_id not in wanted:
            continue
        done = read_done(work, job_id)
        if done is None:
            reason = _worker_gone(work, job_id, record)
            if reason is None:
                continue
            with _file_lock(job_dir(work, job_id) / ".lifecycle.lock"):
                # A worker or cancellation may have published in the meantime.
                done = read_done(work, job_id)
                if done is None:
                    child = _read_int(child_pid_path(work, job_id))
                    if child is not None:
                        _kill_group(child, grace=1.0)
                    done = {
                        "schema": DONE_SCHEMA,
                        "job_id": job_id,
                        "action": str(record.get("action") or "command"),
                        "status": "failed",
                        "exit_code": None,
                        "error": reason,
                        "finished_at": clock.utcnow(),
                    }
                    worker_driver_for(str(done.get("action") or "command")).on_complete_record(
                        job_dir(work, job_id), done,
                    )
                    _write_json(done_path(work, job_id), done)
        if _ingest(work, job_id, done):
            ended.append(job_id)
    return ended


def _report(job_id: str, record: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "id": job_id,
        "status": str(record.get("status") or "failed"),
        "exit_code": record.get("exit_code"),
        "error": str(record.get("error") or ""),
        "result": str(record.get("result") or ""),
    }


def waiters_dir(work_dir: str | Path) -> Path:
    """Where a blocked ``wait`` leaves a marker, so the Stop hook knows someone is waiting."""

    return jobs_root(work_dir) / hook.WAITERS_DIR


@contextlib.contextmanager
def _waiting(work: Path, ids: Sequence[str]) -> Iterator[None]:
    marker = waiters_dir(work) / f"{os.getpid()}.{secrets.token_hex(4)}.json"
    marker.parent.mkdir(parents=True, exist_ok=True)
    document = {"pid": os.getpid(), "start": hook.process_start(os.getpid()), "jobs": list(ids)}
    marker.write_text(json.dumps(document) + "\n", encoding="utf-8")
    try:
        yield
    finally:
        marker.unlink(missing_ok=True)


def wait(
    work_dir: str | Path,
    ids: Sequence[str] | None = None,
    *,
    any_: bool = False,
    timeout: float | None = None,
    interval: float = 0.2,
    follow_state: bool = False,
    since_revision: int | None = None,
) -> dict[str, Any]:
    """Block until the requested jobs end (or the first one, with ``any_``).

    Returns ``{"timed_out": bool, "running": [id], "jobs": [record]}``.  A
    failed job is reported in ``jobs``. State observation includes the current
    revision, phase, stage, and whether the revision changed during the wait.
    """

    work = Path(work_dir).resolve()
    state = state_mod.load_state(work) or {}
    known = state.get("jobs") or {}
    observe = follow_state or since_revision is not None
    base_rev = int(since_revision if since_revision is not None else state.get("revision", 0)) if observe else 0
    followed_job = False

    def report(
        current: Mapping[str, Any], running: list[str], ended: list[str], *,
        timed_out: bool = False, state_changed: bool | None = None,
    ) -> dict[str, Any]:
        records = current.get("jobs") or {}
        result = {
            "timed_out": timed_out,
            "running": running,
            "jobs": [_report(job_id, records[job_id]) for job_id in ended],
        }
        if observe:
            revision = int(current.get("revision", 0))
            result.update(
                revision=revision, phase=current.get("phase"), stage=current.get("stage"),
                state_changed=(followed_job or revision > base_rev) if state_changed is None else state_changed,
            )
        return result

    if ids is None:
        requested = hook.running_jobs(state)
        if not requested and any_ and not observe:
            # A job may finish between `dispatch` and `wait`; report that
            # receipt instead of saying there was nothing to wait for.
            ended = [job_id for job_id, record in known.items() if record.get("status") in _TERMINAL]
            requested = (
                [max(ended, key=lambda job_id: str(known[job_id].get("finished_at") or ""))]
                if ended
                else []
            )
    else:
        requested = list(dict.fromkeys(ids))
    for job_id in requested:
        if job_id not in known:
            raise JobError(f"job {job_id!r} does not exist")

    idle = ids is None and not requested and observe
    if not requested and (
        not idle or state.get("phase") in ("DONE", "BLOCKED_USER") or int(state.get("revision", 0)) > base_rev
    ):
        return report(state, [], [])

    deadline = None if timeout is None else time.monotonic() + max(timeout, 0.0)
    with _waiting(work, requested):
        while True:
            reconcile(work, None if idle else requested)
            current = state_mod.load_state(work) or {}
            records = current.get("jobs") or {}
            if idle:
                revision = int(current.get("revision", 0))
                running = hook.running_jobs(current)
                if since_revision is not None and revision > base_rev:
                    return report(current, running, [])
                if follow_state and running:
                    requested = running
                    idle = False
                    followed_job = True
                elif revision > base_rev or current.get("phase") in ("DONE", "BLOCKED_USER"):
                    ended = [
                        job_id for job_id, record in sorted(records.items())
                        if record.get("status") in _TERMINAL
                        and (known.get(job_id) or {}).get("status") not in _TERMINAL
                    ]
                    return report(current, [], ended, state_changed=True)
                ended = []
            else:
                ended = [job_id for job_id in requested if records.get(job_id, {}).get("status") in _TERMINAL]
                running = [job_id for job_id in requested if job_id not in ended]
                if ended and (any_ or not running):
                    return report(current, running, ended)
            remaining = None if deadline is None else deadline - time.monotonic()
            if remaining is not None and remaining <= 0:
                return report(current, running, ended, timed_out=True, state_changed=False if idle else None)
            time.sleep(min(interval, remaining) if remaining is not None else interval)
