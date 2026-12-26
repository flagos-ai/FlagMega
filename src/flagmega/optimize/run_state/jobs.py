# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Apply job and measurement verification events."""

from __future__ import annotations

from collections.abc import Mapping, MutableMapping
from typing import Any, cast

from flagmega.optimize import gates
from flagmega.optimize.errors import StateError
from flagmega.optimize.run_state.measurements import _job_evidence, _recompute_best, _recompute_kernel
from flagmega.optimize.run_state.schema import _identifier, _nonempty, _require


def _running_jobs(state: Mapping[str, Any]) -> list[str]:
    return [job_id for job_id, record in (state.get("jobs") or {}).items() if record.get("status") == "running"]


def _set_parallel_jobs(state: dict[str, Any], event: Mapping[str, Any], now: str) -> None:
    limit = event.get("max_parallel_jobs")
    _require(type(limit) is int and limit >= 1, "max_parallel_jobs must be an integer >= 1")
    reason = _nonempty(event.get("reason"), "reason")
    state.setdefault("policy", {})["max_parallel_jobs"] = limit
    state.setdefault("budget", {}).setdefault("scaling", []).append(
        {"at": now, "max_parallel_jobs": limit, "reason": reason}
    )


def _record_job(state: dict[str, Any], event: Mapping[str, Any], now: str) -> None:
    job_id = _identifier(event.get("job_id"), "job_id")
    _require(job_id not in state["jobs"], f"job {job_id!r} is already recorded")
    limit = int(gates.policy_of(state)["max_parallel_jobs"])
    running = _running_jobs(state)
    _require(
        len(running) < limit,
        f"{len(running)} job(s) already running ({', '.join(sorted(running))}); "
        f"max_parallel_jobs is {limit}; `opt wait --any` first",
    )
    pid = event.get("pid")
    _require(pid is None or type(pid) is int, "pid must be an integer")
    state["jobs"][job_id] = {
        "id": job_id,
        "action": _nonempty(event.get("action"), "action"),
        "status": "running",
        "started_at": str(event.get("started_at") or now),
        "loop": (state.get("loop") or {}).get("id"),
        "pid": pid,
        "start_ticks": None,
        "job_file": str(event.get("job_file") or ""),
        "log": str(event.get("log") or ""),
        "worktree": str(event.get("worktree") or ""),
        "label": str(event.get("label") or ""),
    }


def _job_launched(state: dict[str, Any], event: Mapping[str, Any], now: str) -> None:
    job_id = _identifier(event.get("job_id"), "job_id")
    _require(job_id in state["jobs"], f"job {job_id!r} was never recorded")
    record = state["jobs"][job_id]
    _require(record.get("status") == "running", f"job {job_id!r} already ended as {record.get('status')}")
    pid = event.get("pid")
    _require(type(pid) is int and pid > 0, "pid must be a positive integer")
    ticks = event.get("start_ticks")
    _require(ticks is None or type(ticks) is int, "start_ticks must be an integer")
    record["pid"] = pid
    record["start_ticks"] = ticks
    record["launched_at"] = now


def _job_finished(state: dict[str, Any], event: Mapping[str, Any], now: str) -> None:
    job_id = _identifier(event.get("job_id"), "job_id")
    _require(job_id in state["jobs"], f"job {job_id!r} was never recorded")
    status = _nonempty(event.get("status"), "status")
    _require(status in ("succeeded", "failed", "cancelled"), f"unknown job status {status!r}")
    record = state["jobs"][job_id]
    _require(record.get("status") == "running", f"job {job_id!r} already ended as {record.get('status')}")
    record["status"] = status
    record["finished_at"] = str(event.get("finished_at") or now)
    record["exit_code"] = event.get("exit_code")
    record["error"] = str(event.get("error") or "")
    record["result"] = str(event.get("result") or "")
    if isinstance(event.get("gpus"), list):
        record["gpus"] = [dict(item) for item in event["gpus"] if isinstance(item, Mapping)]


def _verify_measurement(state: dict[str, Any], event: Mapping[str, Any], now: str) -> None:
    measurement_id = _identifier(event.get("id"), "id")
    status = _nonempty(event.get("status"), "status")
    _require(status in ("verified", "disputed"), "verification status must be verified or disputed")
    note = str(event.get("note") or "")
    _require(status != "disputed" or bool(note.strip()), "a dispute needs a note")
    verified_by = str(event.get("verified_by") or "").strip()
    if status == "verified" and verified_by:
        jobs = state.get("jobs") or {}
        _require(verified_by in jobs, f"verified_by names job {verified_by!r}, which was never recorded")
        _require(
            jobs[verified_by].get("status") == "succeeded",
            f"verified_by job {verified_by!r} ended as {jobs[verified_by].get('status')!r}; "
            "the verifier must finish before its verdict is recorded",
        )

    targets: list[MutableMapping[str, Any]] = []
    kernel_ids: set[str] = set()
    for kind in ("baseline", "sota_e2e"):
        candidate = state["measurements"].get(kind)
        if isinstance(candidate, Mapping) and candidate.get("id") == measurement_id:
            targets.append(cast(MutableMapping[str, Any], candidate))
    for candidate in state["measurements"]["candidates"]:
        if candidate.get("id") == measurement_id:
            targets.append(cast(MutableMapping[str, Any], candidate))
    for kernel_id, record in [
        *(state["kernels"] or {}).items(),
        *((state.get("kernel_archive") or {}).items()),
    ]:
        found = False
        if isinstance(record.get("sota"), Mapping) and record["sota"].get("id") == measurement_id:
            targets.append(cast(MutableMapping[str, Any], record["sota"]))
            found = True
        for candidate in record.get("results") or []:
            if candidate.get("id") == measurement_id:
                targets.append(cast(MutableMapping[str, Any], candidate))
                found = True
        if found:
            kernel_ids.add(kernel_id)
    if not targets:
        raise StateError(f"measurement {measurement_id!r} is not recorded")

    for target in targets:
        if status == "verified":
            _require(
                gates.runs_consistent(target),
                f"measurement {measurement_id!r} cannot be verified: it needs at least "
                f"{gates.MIN_RUNS} runs whose {target.get('statistic', 'median')} is its value",
            )
            loop_id = (
                target.get("loop")
                if target.get("kind") in ("candidate", "kernel_result", "sota_per_op")
                else None
            )
            timings = _job_evidence(state, target, loop_id)
            if timings is not None:
                target["runs_ms"] = timings
        target["status"] = status
        target["verified_by"] = str(event.get("verified_by") or "verifier")
        target["verified_at"] = now
        if note:
            target["note"] = note
    _recompute_best(state)
    for kernel_id in kernel_ids:
        _recompute_kernel(state, kernel_id)
