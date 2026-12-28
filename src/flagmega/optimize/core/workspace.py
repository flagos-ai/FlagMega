# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Stdlib-only optimization workspace paths, pointer resolution, and process helpers.

Kept strictly stdlib-only so standalone hooks (``harness/hook.py``) and every
core layer can share a single source of truth without importing the compiler.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

LOCAL_DIR_NAME = ".local"
WORK_DIR_NAME = "optimize"
JOBS_DIR = "jobs"
WAITERS_DIR = ".waiters"

WORK_ENV = "FLAGMEGA_OPT_WORK_DIR"
PROJECT_ENV = "CLAUDE_PROJECT_DIR"
PYTHON_ENV = "FLAGMEGA_PYTHON"

POINTER_FILE = ".claude/flagmega-opt.json"
POINTER_SCHEMA = "flagmega.optimize-pointer/v1"
POINTER_MAX_BYTES = 64 * 1024

STATE_SCHEMA = "flagmega.optimize.run/v2"


def optimize_dir(work_dir: os.PathLike[str] | str) -> Path:
    """Return ``<work>/.local/optimize``."""
    return Path(work_dir) / LOCAL_DIR_NAME / WORK_DIR_NAME


def state_dir(work_dir: os.PathLike[str] | str) -> Path:
    return optimize_dir(work_dir) / "state"


def state_path(work_dir: os.PathLike[str] | str) -> Path:
    return state_dir(work_dir) / "run.json"


def events_path(work_dir: os.PathLike[str] | str) -> Path:
    return state_dir(work_dir) / "events.jsonl"


def lock_path(work_dir: os.PathLike[str] | str) -> Path:
    return state_dir(work_dir) / "lock"


def jobs_root(work_dir: os.PathLike[str] | str) -> Path:
    return optimize_dir(work_dir) / JOBS_DIR


def waiters_dir(work_dir: os.PathLike[str] | str) -> Path:
    return jobs_root(work_dir) / WAITERS_DIR


def atomic_write_text(path: Path, text: str) -> None:
    """Replace ``path`` with ``text`` without ever exposing a partial file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def _has_task(directory: Path) -> bool:
    run = optimize_dir(directory)
    return (run / "task.yaml").is_file() or (run / "state" / "run.json").is_file()


def _read_project_pointer(project: Path) -> Path | None:
    try:
        with (project / POINTER_FILE).open("rb") as handle:
            content = handle.read(POINTER_MAX_BYTES + 1)
        if len(content) > POINTER_MAX_BYTES:
            return None
        data = json.loads(content)
        if not isinstance(data, dict) or data.get("schema") != POINTER_SCHEMA:
            return None
        work_dir = data.get("work_dir")
        if isinstance(work_dir, str):
            work = Path(work_dir)
            if work.is_absolute() and _has_task(work):
                return work
    except (OSError, ValueError, RecursionError):
        pass
    return None


def find_work_dir(
    start: os.PathLike[str] | str | None = None,
    *,
    checkout_root: Path | None = None,
) -> Path | None:
    """Find the configured run, the project pointer, or a task above ``start``."""
    configured = os.environ.get(WORK_ENV, "").strip()
    if configured:
        root = Path(configured).expanduser().resolve()
        return root if _has_task(root) else None
    project = os.environ.get(PROJECT_ENV, "").strip()
    if not project:
        # Direct invocations from the source checkout do not get Claude's environment.
        checkout = checkout_root if checkout_root is not None else Path(__file__).absolute().parents[4]
        if Path(os.path.abspath(start or ".")).is_relative_to(checkout):
            project = str(checkout)
    if project and Path(os.path.abspath(start or ".")).is_relative_to(Path(project).absolute()):
        work = _read_project_pointer(Path(project))
        if work is not None:
            return work
    current = Path(start or Path.cwd()).resolve()
    for directory in (current, *current.parents):
        if _has_task(directory):
            return directory
    return None


def running_jobs(state: Mapping[str, Any] | None) -> list[str]:
    jobs = (state or {}).get("jobs") or {}
    if not isinstance(jobs, Mapping):
        return []
    return sorted(
        str(job_id) for job_id, record in jobs.items()
        if isinstance(record, Mapping) and record.get("status") == "running"
    )


def process_start(pid: int) -> int | None:
    """The start time of ``pid`` in clock ticks, or ``None`` when it is gone (Linux)."""
    try:
        text = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
    except OSError:
        return None
    fields = text[text.rfind(")") + 2:].split()
    try:
        return None if fields[0] in ("Z", "X") else int(fields[19])
    except (IndexError, ValueError):
        return None


def _pid_exists(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def live_waiters(work: Path) -> list[int]:
    """Pids of ``flagmega opt wait`` calls still blocked on this run's jobs."""
    directory = waiters_dir(work)
    if not directory.is_dir():
        return []
    alive = []
    for entry in directory.glob("*.json"):
        try:
            marker = json.loads(entry.read_text(encoding="utf-8"))
            pid = int(marker["pid"])
        except (OSError, ValueError, TypeError, KeyError):
            continue
        if Path("/proc/self/stat").is_file():
            started = process_start(pid)
            live = started is not None and marker.get("start") == started
        else:
            live = _pid_exists(pid)
        if live:
            alive.append(pid)
    return sorted(alive)
