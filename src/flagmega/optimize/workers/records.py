# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Worker record paths, persistence, and process identity."""

from __future__ import annotations

import contextlib
import json
import os
import re
import secrets
import signal
import time
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

from flagmega.optimize.core import clock
from flagmega.optimize.core import workspace as hook
from flagmega.optimize.core.errors import TaskError
from flagmega.optimize.model import task as task_mod

try:
    import fcntl
except ImportError:
    fcntl = None


JOB_SCHEMA = "flagmega.optimize.job/v1"


DONE_SCHEMA = "flagmega.optimize.job.done/v1"


JOBS_DIR = "jobs"


ACTIONS = ("codex", "command")


DEFAULT_MODEL = "gpt-6.2-sol"


DEFAULT_EFFORT = "high"


DEFAULT_SANDBOX = "danger-full-access"


LEASE_WAIT_SECONDS = 900.0


KILL_GRACE_SECONDS = 5.0


UNLAUNCHED_GRACE_SECONDS = 60.0


_JOB_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")


_CODEX_THREAD_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}$")


_TERMINAL = ("succeeded", "failed", "cancelled")


def jobs_root(work_dir: str | Path) -> Path:
    return task_mod.optimize_dir(work_dir) / JOBS_DIR


def local_cache_dir(work_dir: str | Path) -> Path:
    return Path(work_dir).resolve() / hook.LOCAL_DIR_NAME / "cache"


def job_dir(work_dir: str | Path, job_id: str) -> Path:
    return jobs_root(work_dir) / job_id


def valid_job_id(job_id: str) -> bool:
    return bool(_JOB_ID.fullmatch(job_id))


def done_path(work_dir: str | Path, job_id: str) -> Path:
    return job_dir(work_dir, job_id) / "done.json"


def pid_path(work_dir: str | Path, job_id: str) -> Path:
    return job_dir(work_dir, job_id) / "pid"


def child_pid_path(work_dir: str | Path, job_id: str) -> Path:
    return job_dir(work_dir, job_id) / "child.pid"


def new_job_id() -> str:
    return f"j{int(time.time())}-{secrets.token_hex(2)}"


def codex_binary() -> str:
    return os.environ.get("FLAGMEGA_CODEX_BIN") or "codex"


def _write_json(path: Path, document: Mapping[str, Any]) -> None:
    task_mod.atomic_write_text(
        path, json.dumps(dict(document), indent=2, sort_keys=True) + "\n"
    )


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return document if isinstance(document, dict) else None


def log_records(path: Path) -> Iterator[tuple[str, dict[str, Any] | None]]:
    """Read JSONL events and plain lines without retaining an unbounded line."""

    try:
        stream = path.open(encoding="utf-8", errors="replace")
    except OSError:
        return
    with stream:
        limit = 256 * 1024
        while line := stream.readline(limit):
            if len(line) == limit and not line.endswith("\n"):
                while rest := stream.readline(limit):
                    if rest.endswith("\n"):
                        break
                yield line[:399] + "…", None
                continue
            line = line.strip()
            if line:
                try:
                    value = json.loads(line) if line.startswith("{") else None
                except (ValueError, RecursionError):
                    value = None
                yield line, value if isinstance(value, dict) else None


def _thread_from_event(event: Mapping[str, Any]) -> str | None:
    value = event.get("thread_id")
    return value if (
        event.get("type") == "thread.started" and isinstance(value, str) and _CODEX_THREAD_ID.fullmatch(value)
    ) else None


def codex_thread_id(directory: Path, done: Mapping[str, Any]) -> str | None:
    value = done.get("codex_thread_id")
    if isinstance(value, str) and _CODEX_THREAD_ID.fullmatch(value):
        return value
    return next((thread for _, event in log_records(directory / "log.txt")
                 if event and (thread := _thread_from_event(event))), None)


def _pin_codex_thread(directory: Path, done: dict[str, Any]) -> None:
    if done.get("action") == "codex" and (thread := codex_thread_id(directory, done)):
        done["codex_thread_id"] = thread


def _resume_codex(work: Path, action: str, job_id: str) -> tuple[str, dict[str, Any]]:
    if action != "codex":
        raise TaskError("--resume-job requires a Codex job")
    if not valid_job_id(job_id):
        raise TaskError(f"invalid previous job id {job_id!r}")
    directory = job_dir(work, job_id)
    command = _read_json(directory / "command.json")
    if not command or command.get("action") != "codex":
        raise TaskError(f"previous job {job_id!r} is not a recorded Codex job")
    thread = codex_thread_id(directory, _read_json(directory / "done.json") or {})
    if not thread:
        raise TaskError(f"previous Codex job {job_id!r} has no recorded thread_id")
    return thread, command


def _codex_argv(codex, root, directory, model, effort, sandbox, thread):
    config = ["-m", model, "-c", f"model_reasoning_effort={effort}"]
    output = ["--json", "-o", str(directory / "last.md")]
    if thread:
        # Resume reads the working directory from the worker, and takes sandbox
        # settings as config overrides rather than exec's fresh-session flags.
        config += ["-c", f"sandbox_mode={json.dumps(sandbox)}"]
        if sandbox == "workspace-write":
            config += ["-c", f"sandbox_workspace_write.writable_roots={json.dumps([str(directory)])}"]
        return [codex, "exec", "resume", thread, *config, *output, "-"]
    return [codex, "exec", "-C", str(root), *config, "-s", sandbox, "--add-dir", str(directory), *output]


def _read_int(path: Path) -> int | None:
    try:
        return int(path.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return None


@contextlib.contextmanager
def _file_lock(path: Path) -> Iterator[None]:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        if fcntl is not None:
            fcntl.flock(handle, fcntl.LOCK_EX)
        yield


def _proc_stat(pid: int) -> tuple[str, int] | None:
    """``(state, start_ticks)`` from ``/proc/<pid>/stat``, or ``None`` when absent."""

    try:
        text = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
    except OSError:
        return None
    fields = text[text.rfind(")") + 2 :].split()
    try:
        return fields[0], int(fields[19])
    except (IndexError, ValueError):
        return None


def start_ticks(pid: int) -> int | None:
    stat = _proc_stat(pid)
    return stat[1] if stat else None


def _reap(pid: int) -> None:
    with contextlib.suppress(ChildProcessError, OSError):
        os.waitpid(pid, os.WNOHANG)


def alive(pid: int, ticks: int | None = None) -> bool:
    """True while ``pid`` runs; zombies and recycled pids count as dead."""

    if pid <= 0:
        return False
    stat = _proc_stat(pid)
    if stat is not None:
        state, started = stat
        if state in ("Z", "X"):
            _reap(pid)
            return False
        return ticks is None or started == ticks
    if Path("/proc/self/stat").exists():
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _kill_group(pgid: int, grace: float = KILL_GRACE_SECONDS) -> None:
    """Terminate a process group, escalating to SIGKILL after ``grace`` seconds."""

    try:
        os.killpg(pgid, signal.SIGTERM)
    except (ProcessLookupError, PermissionError):
        return
    deadline = time.monotonic() + grace
    while time.monotonic() < deadline:
        try:
            os.killpg(pgid, 0)
        except (ProcessLookupError, PermissionError):
            return
        time.sleep(0.05)
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(pgid, signal.SIGKILL)


def session_pid() -> int:
    """The invoking terminal session, shared by its separate CLI invocations."""

    try:
        override = int(os.environ.get("FLAGMEGA_ORCHESTRATOR_PID", ""))
    except ValueError:
        override = 0
    parent = os.getppid()
    return override if override > 0 else parent if parent > 1 else os.getpid()


def leader_info(work_dir: str | Path) -> dict[str, Any]:
    lease = _read_json(jobs_root(work_dir) / ".leader.json") or {}
    pid, ticks = lease.get("pid"), lease.get("start")
    if type(pid) is int and (ticks is None or type(ticks) is int) and alive(pid, ticks):
        return {"pid": pid, "live": True, "self": pid == session_pid(), "updated_at": lease.get("updated_at")}
    return {"pid": None, "live": False, "self": False}


def claim_leader(work_dir: str | Path, *, force: bool = False) -> dict[str, Any]:
    path = jobs_root(work_dir) / ".leader.json"
    with _file_lock(path.with_suffix(".lock")):
        current = leader_info(work_dir)
        if current["live"] and not current["self"] and not force:
            return {**current, "claimed": False}
        pid = session_pid()
        _write_json(path, {"pid": pid, "start": start_ticks(pid), "updated_at": clock.utcnow()})
        return {**leader_info(work_dir), "claimed": True}


def read_done(work_dir: str | Path, job_id: str) -> dict[str, Any] | None:
    document = _read_json(done_path(work_dir, job_id))
    if document is None or document.get("schema") != DONE_SCHEMA:
        return None
    if document.get("job_id") != job_id or document.get("status") not in _TERMINAL:
        return None
    return document


def _ingest(work_dir: str | Path, job_id: str, done: Mapping[str, Any]) -> bool:
    from flagmega.optimize import state as state_mod
    from flagmega.optimize.core.errors import OptimizeError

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
