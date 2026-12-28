# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Run detached jobs with leases and persist their results."""

from __future__ import annotations

import contextlib
import errno
import json
import os
import shutil
import subprocess
import tempfile
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from flagmega.optimize import state as state_mod
from flagmega.optimize.core import clock
from flagmega.optimize.core import lease as resources
from flagmega.optimize.core.errors import JobError, ResourceError
from flagmega.optimize.model import task as task_mod
from flagmega.optimize.workers.checkouts import worker_environment
from flagmega.optimize.workers.records import (
    DONE_SCHEMA,
    LEASE_WAIT_SECONDS,
    _file_lock,
    _kill_group,
    _pin_codex_thread,
    _read_json,
    _write_json,
    child_pid_path,
    done_path,
    job_dir,
    local_cache_dir,
    start_ticks,
)


def _wait_leases(document: Mapping[str, Any], job_id: str, *, vendor: str | None = None) -> list[resources.Lease]:
    """Lease the requested cards, waiting up to the job's lease budget."""

    timeout = document.get("timeout")
    budget = float(timeout) if timeout is not None else LEASE_WAIT_SECONDS
    deadline = time.monotonic() + max(budget, 0.0)
    explicit = [resources.as_device(item) for item in document.get("gpus") or []]
    count = int(document.get("gpu_count") or 0)
    model = str(document.get("gpu_model") or "")

    pool = [] if explicit else sorted(
        (device for device in resources.detect_devices(vendor=vendor)
         if resources.matches_model(device, model)),
        key=lambda device: device["index"],
    )
    while True:
        leases: list[resources.Lease] = []
        if explicit:
            for device in sorted(explicit, key=resources.lease_key):
                lease = resources.try_lease(device, job=job_id)
                if lease is None:
                    break
                leases.append(lease)
            if len(leases) == len(explicit):
                return leases
        else:
            for device in pool:
                if len(leases) == count:
                    break
                lease = resources.try_lease(device, job=job_id)
                if lease is not None:
                    leases.append(lease)
            if len(leases) == count:
                return leases
        for lease in leases:
            lease.release()
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            if explicit:
                busy = ", ".join(str(device["index"]) for device in explicit)
                raise ResourceError(f"GPU {busy} is busy")
            raise ResourceError(f"{count} free GPU(s) matching {model!r} are not available")
        time.sleep(min(0.2, remaining))


def _visible_devices(leases: Sequence[resources.Lease]) -> str:
    return ",".join(
        str(lease.device.get("uuid") or lease.index) for lease in leases
    )


_CACHE_COPY_PREFIX = ".flagmega-copy-"


def _link_cache_file(source: Path, target: Path) -> None:
    """Publish an immutable cache entry without replacing a concurrent writer's file."""

    if target.exists():
        return
    try:
        os.link(source, target)
    except FileExistsError:
        return
    except OSError as error:
        if error.errno != errno.EXDEV:
            raise
        # Copy onto the destination filesystem before publishing with a hardlink.
        with tempfile.TemporaryDirectory(prefix=_CACHE_COPY_PREFIX, dir=target.parent) as staging:
            copy = Path(staging) / target.name
            shutil.copy2(source, copy)
            with contextlib.suppress(FileExistsError):
                os.link(copy, target)


def _merge_triton_cache(source: Path, target: Path, *, completed_only: bool = False) -> None:
    if source == target:
        return
    target.mkdir(parents=True, exist_ok=True)
    for directory, subdirs, files in os.walk(source):
        parent = Path(directory)
        subdirs[:] = [
            name for name in subdirs
            if not name.startswith((".", "tmp")) and parent / name != target
        ]
        entries = [
            parent / name for name in files
            if not name.startswith((".", "tmp"))
            and not (parent / name).is_symlink() and (parent / name).is_file()
        ]
        if completed_only and not any(
            entry.match("__grp__*.json") or entry.suffix == ".so" for entry in entries
        ):
            continue
        destination = target / parent.relative_to(source)
        destination.mkdir(parents=True, exist_ok=True)
        # A concurrent reader can use a group as it sees its marker.
        for entry in sorted(entries, key=lambda path: path.match("__grp__*.json")):
            _link_cache_file(entry, destination / entry.name)


def exec_job(work_dir: str | Path, job_id: str) -> dict[str, Any]:
    """Run one prepared job to completion and record the outcome."""

    from flagmega.optimize.model.snapshot import task_device_from_snapshot as task_device
    from flagmega.optimize.workers.records import _ingest, read_done

    work = Path(work_dir).resolve()
    directory = job_dir(work, job_id)
    lifecycle_lock = directory / ".lifecycle.lock"
    if (existing := read_done(work, job_id)) is not None and existing["status"] == "cancelled":
        _ingest(work, job_id, existing)
        return existing
    document = _read_json(directory / "command.json")
    if document is None:
        raise JobError(f"job {job_id!r} has no command.json")
    action = str(document.get("action") or "command")
    needs_gpu = bool(document.get("gpus")) or int(document.get("gpu_count") or 0) > 0

    started = clock.utcnow()
    status = "failed"
    exit_code: int | None = None
    error = ""
    leases: list[resources.Lease] = []
    devices: list[dict[str, Any]] = []
    stdout = (directory / "log.txt").open("ab")
    stdin: Any = subprocess.DEVNULL
    try:
        waited = 0.0
        if needs_gpu:
            started_wait = time.monotonic()
            vendor = task_device(work).get("vendor")
            leases = _wait_leases(document, job_id, vendor=vendor)
            waited = time.monotonic() - started_wait
            devices = [dict(lease.device) for lease in leases]
        environment, cwd, cache_paths = _prepare_job_environment(work, leases, document, job_id, directory)
        prompt = Path(str(document.get("prompt") or ""))
        if action == "codex" and prompt.is_file():
            stdin = prompt.open("rb")
        timeout = document.get("timeout")
        if timeout is not None:
            timeout = max(0.0, float(timeout) - waited)

        if cache_paths:
            _merge_triton_cache(*cache_paths)
        # The workload runs in its own process group and inherits the lease
        # descriptors, so the cards stay held while any of it is alive.
        with _file_lock(lifecycle_lock):
            existing = read_done(work, job_id)
            if existing is not None and existing["status"] == "cancelled":
                _ingest(work, job_id, existing)
                return existing
            child = subprocess.Popen(
                [str(part) for part in document["argv"]],
                cwd=cwd,
                env=environment,
                stdin=stdin,
                stdout=stdout,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                pass_fds=tuple(lease.fileno() for lease in leases),
            )
            pid_file = child_pid_path(work, job_id)
            pid_file.with_suffix(".start").write_text(f"{start_ticks(child.pid)}\n", encoding="utf-8")
            pid_file.write_text(f"{child.pid}\n", encoding="utf-8")
        try:
            exit_code = child.wait(timeout=timeout)
            status = "succeeded" if exit_code == 0 else "failed"
            if exit_code != 0:
                error = f"exit code {exit_code}"
        except subprocess.TimeoutExpired:
            _kill_group(child.pid)
            child.wait()
            exit_code = None
            status = "failed"
            error = f"timed out after {document.get('timeout')}s"
        finally:
            # Whatever the workload left in its group must not outlive the lease.
            _kill_group(child.pid, grace=1.0)
        if cache_paths:
            seed_path, triton_path = cache_paths
            try:
                _merge_triton_cache(triton_path, seed_path, completed_only=exit_code != 0)
            except OSError as exception:
                stdout.write(f"cannot harvest the Triton cache: {exception}\n".encode())
    except ResourceError as exception:
        status = "failed"
        error = str(exception)
    except OSError as exception:
        status = "failed"
        error = f"cannot start the job: {exception}"
    finally:
        if stdin is not subprocess.DEVNULL:
            stdin.close()
        stdout.close()
        for lease in leases:
            lease.release()

    result_path = directory / "result.json"
    status, error, result_ok = _read_completed_job_result(result_path, action, status, error)

    last_message = ""
    last_path = directory / "last.md"
    if last_path.is_file():
        last_message = last_path.read_text(encoding="utf-8", errors="replace")[-4000:]

    done = {
        "schema": DONE_SCHEMA,
        "job_id": job_id,
        "action": action,
        "status": status,
        "exit_code": exit_code,
        "error": error,
        "result": str(result_path) if result_ok else "",
        "result_ok": result_ok,
        "last_message": last_message,
        "gpus": devices,
        "started_at": started,
        "finished_at": clock.utcnow(),
    }
    return _commit_job_done_record(lifecycle_lock, work, job_id, done)


def _commit_job_done_record(lifecycle_lock, work, job_id, done):
    from flagmega.optimize.workers.records import _ingest, read_done

    with _file_lock(lifecycle_lock):
        existing = read_done(work, job_id)
        if existing is not None and existing["status"] == "cancelled":
            _ingest(work, job_id, existing)
            return existing
        _pin_codex_thread(job_dir(work, job_id), done)
        _write_json(done_path(work, job_id), done)
        if not _ingest(work, job_id, done):
            record = ((state_mod.load_state(work) or {}).get("jobs") or {}).get(job_id) or {}
            if record.get("status") == "running":
                done["state_error"] = "could not record job_finished"
                _write_json(done_path(work, job_id), done)
    return done


def _prepare_job_environment(work, leases, document, job_id, directory):
    environment = worker_environment(document.get("worktree"))
    environment["FLAGMEGA_JOB_ID"] = job_id
    environment["FLAGMEGA_JOB_DIR"] = str(directory)
    environment["FLAGMEGA_WORK_DIR"] = str(work)
    task_mod.ignore_local_dir(work)
    cache = local_cache_dir(work)
    for name in ("rdata-cache", "triton-seed", "integrity"):
        (cache / name).mkdir(parents=True, exist_ok=True)
    environment.setdefault("FLAGMEGA_OPT_CACHE_DIR", str(cache))
    environment.setdefault("FLAGMEGA_OPT_RDATA_CACHE_DIR", str(cache / "rdata-cache"))
    environment.setdefault("FLAGMEGA_OPT_TRITON_SEED_DIR", str(cache / "triton-seed"))
    environment.setdefault("TRITON_CACHE_DIR", str(directory / "triton-cache"))
    cwd = Path(document["worktree"])
    seed = environment["FLAGMEGA_OPT_TRITON_SEED_DIR"]
    triton = environment["TRITON_CACHE_DIR"]
    cache_paths = ((cwd / seed).resolve(), (cwd / triton).resolve()) if seed and triton else None
    if leases and any(lease.device.get("vendor") == "ascend" for lease in leases):
        if any(lease.device.get("vendor") != "ascend" for lease in leases):
            raise ResourceError("A job cannot combine Ascend and CUDA device leases.")
        environment.pop("CUDA_VISIBLE_DEVICES", None)
        environment["ASCEND_RT_VISIBLE_DEVICES"] = ",".join(str(lease.index) for lease in leases)
    elif leases:
        environment["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        environment["CUDA_VISIBLE_DEVICES"] = _visible_devices(leases)
    return environment, cwd, cache_paths


def _read_completed_job_result(result_path, action, status, error):
    result_ok = None
    if result_path.is_file():
        try:
            result = json.loads(result_path.read_text(encoding="utf-8"))
            if not isinstance(result, dict):
                raise ValueError("result.json must be a JSON object")
            reported = result.get("status")
            if action == "codex" and reported != "succeeded":
                raise ValueError(f"a codex result.json must report \"status\": \"succeeded\", not {reported!r}")
            if reported in ("failed", "cancelled") and status == "succeeded":
                status = "failed"
                error = f"the job reported {reported!r} in result.json"
            result_ok = True
        except (OSError, json.JSONDecodeError, ValueError) as exception:
            result_ok = False
            if status == "succeeded":
                status = "failed"
                error = f"invalid result.json: {exception}"
    elif action == "codex" and status == "succeeded":
        status = "failed"
        error = "the codex job did not write result.json"
    return status, error, result_ok
