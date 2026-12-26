#!/usr/bin/env python3
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Claude Code hooks for the ``flagmega opt`` workflow.

The hooks keep a long-running orchestrator on the workflow: they re-inject the
brief at session start, after compaction, and on every prompt; they refuse
polling while jobs run, direct ``codex exec`` launches that bypass the job
table, hand edits of the run state, and direct file-tool edits of compiler or
kernel source; and they refuse to end a turn while jobs run with nothing
waiting on them.

This file is stdlib-only and is executed by path (``python3 hook.py guard``),
so a hook never pays for importing the compiler.  Every hook fails open: no
active task, an unreadable state, or an unexpected payload prints nothing and
exits 0.  Only a deliberate refusal exits 2, which Claude Code reports back to
the model with the reason on stderr.

    python3 hook.py context   # SessionStart / UserPromptSubmit
    python3 hook.py guard     # PreToolUse (Bash, Write, Edit, MultiEdit, NotebookEdit)
    python3 hook.py stop      # Stop
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections.abc import Iterable, Mapping
from pathlib import Path
from runpy import run_path
from typing import Any

# The hook also runs via python -I by path, where no package imports are
# available. Read its adjacent stdlib-only policy using an anchored file path.
_policy = run_path(str(Path(__file__).with_name("commands") / "shell_policy.py"))
commands = _policy["commands"]
launches_codex = _policy["launches_codex"]
polls = _policy["polls"]
touches_state = _policy["touches_state"]
writes_source = _policy["writes_source"]
_guard_worker_command = _policy["_guard_worker_command"]
_inside_state = _policy["_inside_state"]
_inside_worker_job = _policy["_inside_worker_job"]
_worker_path = _policy["_worker_path"]
LOCAL_DIR_NAME = _policy["LOCAL_DIR_NAME"]
MIN_WAIT_TIMEOUT_SECONDS = _policy["MIN_WAIT_TIMEOUT_SECONDS"]
STATE_REASON = _policy["STATE_REASON"]
WORK_DIR_NAME = _policy["WORK_DIR_NAME"]
optimize_dir = _policy["optimize_dir"]
worker_command_allowed = _policy["worker_command_allowed"]
worker_command_error = _policy["worker_command_error"]


WORK_ENV = "FLAGMEGA_OPT_WORK_DIR"


PROJECT_ENV = "CLAUDE_PROJECT_DIR"


PYTHON_ENV = "FLAGMEGA_PYTHON"


WAITERS_DIR = ".waiters"


POINTER_FILE = ".claude/flagmega-opt.json"


POINTER_SCHEMA = "flagmega.optimize-pointer/v1"


POINTER_MAX_BYTES = 64 * 1024


#: The snapshot schema the hook understands; hook.py stays stdlib-only and
#: cannot import the state machine.
STATE_SCHEMA = "flagmega.optimize.run/v2"


ALLOW = 0


BLOCK = 2


SOURCE_REASON = (
    "An optimization run is active and the orchestrator cannot edit compiler or kernel source. "
    "Run `flagmega opt dispatch --kind codex --prompt-file <the filled executor prompt>` "
    "and record the result with `flagmega opt measure`."
)


CONTRACT = (
    "[flagmega opt] contract: act only through `flagmega opt` (it refuses illegal steps); "
    "never poll — start `flagmega opt wait --any` in the background and end the turn; "
    "ask the user with `flagmega opt block`; quote numbers only from `flagmega opt status`/`gate`."
)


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


def find_work_dir(start: os.PathLike[str] | str | None = None) -> Path | None:
    """Find the configured run, the project pointer, or a task above ``start``."""

    configured = os.environ.get(WORK_ENV, "").strip()
    if configured:
        root = Path(configured).expanduser().resolve()
        return root if _has_task(root) else None
    project = os.environ.get(PROJECT_ENV, "").strip()
    if not project:
        # Direct invocations from the source checkout do not get Claude's environment.
        checkout = Path(__file__).absolute().parents[3]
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


def read_state(work: Path) -> dict[str, Any] | None:
    """The run snapshot, or ``None`` before the first command writes one.

    An unreadable, corrupt, or unfamiliar snapshot raises; ``main`` fails open
    on any exception, so a broken state never blocks the session.
    """

    path = optimize_dir(work) / "state" / "run.json"
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    if (
        not isinstance(data, dict)
        or data.get("schema") != STATE_SCHEMA
        or not isinstance(data.get("phase"), str)
    ):
        raise ValueError(f"{path}: not a {STATE_SCHEMA} snapshot")
    return data


def active_worker_job(work: Path, state: Mapping[str, Any] | None = None) -> str | None:
    """Identify a dispatched executor only in the run that owns it."""

    job_id = os.environ.get("FLAGMEGA_JOB_ID", "").strip()
    if not job_id:
        return None
    worker_work = os.environ.get("FLAGMEGA_WORK_DIR", "").strip()
    if worker_work and Path(worker_work).expanduser().resolve() == work.resolve():
        return job_id
    if (((state or {}).get("jobs") or {}).get(job_id) or {}).get("status") == "running":
        return job_id
    return None


def is_active(work: Path | None, state: Mapping[str, Any] | None) -> bool:
    """A frozen task without a report is active; a draft or a reported run is not."""

    if work is None:
        return False
    if state is None:
        return (optimize_dir(work) / "task.frozen.yaml").is_file()
    return not (state.get("phase") == "DONE" and state.get("report"))


def running_jobs(state: Mapping[str, Any] | None) -> list[str]:
    jobs = (state or {}).get("jobs") or {}
    if not isinstance(jobs, Mapping):
        return []
    return sorted(str(job_id) for job_id, record in jobs.items() if isinstance(record, Mapping)
                  and record.get("status") == "running")


def waiters_dir(work: Path) -> Path:
    return optimize_dir(work) / "jobs" / WAITERS_DIR


def process_start(pid: int) -> int | None:
    """The start time of ``pid`` in clock ticks, or ``None`` when it is gone (Linux)."""

    try:
        text = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
    except OSError:
        return None
    fields = text[text.rfind(")") + 2 :].split()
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
    """Pids of ``flagmega opt wait`` calls still blocked on this run's jobs.

    A marker counts only while its pid runs with the start time it recorded,
    so a crashed wait whose pid was reused never vouches for a new process.
    """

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
        else:  # no procfs: a live pid is the best evidence available
            live = _pid_exists(pid)
        if live:
            alive.append(pid)
    return sorted(alive)


def guard(payload: Mapping[str, Any], work: Path | None = None) -> str | None:
    """The reason to refuse this tool call, or ``None`` to let it run."""

    work = work if work is not None else find_work_dir(payload.get("cwd") or None)
    state = read_state(work) if work is not None else None
    if work is None:
        return None
    worker_job = active_worker_job(work, state)
    if not worker_job and not is_active(work, state):
        return None
    tool = str(payload.get("tool_name") or "")
    tool_input = payload.get("tool_input") or {}
    if not isinstance(tool_input, Mapping):
        return None
    cwd = payload.get("cwd") or None

    if tool == "Bash":
        command = str(tool_input.get("command") or "")
        if launches_codex(command):
            if worker_job:
                return f"dispatched worker job {worker_job!r} cannot launch another codex executor"
            return (
                "launch codex through `flagmega opt dispatch --prompt-file <prompt.md> --label <what>` "
                "so the job is recorded, leased to a GPU, and awaitable with `flagmega opt wait`"
            )
        if worker_job:
            return _guard_worker_command(command, work, cwd, worker_job)
        if touches_state(command):
            return STATE_REASON
        jobs = running_jobs(state)
        if jobs and polls(command):
            return (
                f"{len(jobs)} job(s) are running ({', '.join(jobs)}); do not poll. Start "
                "`flagmega opt wait --any` as a background command and end the turn — "
                "you are woken when a job finishes"
            )
        return None

    if tool in {"Write", "Edit", "MultiEdit", "NotebookEdit"}:
        target = str(tool_input.get("file_path") or tool_input.get("notebook_path") or "")
        if worker_job:
            path = _worker_path(target, work, worker_job)
            if _inside_worker_job(path, work, cwd, worker_job):
                return None
            if path != target:
                return STATE_REASON
        if _inside_state(target, work, cwd):
            return STATE_REASON
        if not worker_job and writes_source(target, work, cwd):
            return SOURCE_REASON
    return None


def stop(payload: Mapping[str, Any], work: Path | None = None) -> str | None:
    """The reason to refuse ending the turn, or ``None``."""

    if payload.get("stop_hook_active"):
        return None
    work = work if work is not None else find_work_dir(payload.get("cwd") or None)
    state = read_state(work) if work is not None else None
    if work is None or active_worker_job(work, state) or not is_active(work, state) or state is None:
        return None
    if state.get("phase") in ("BLOCKED_USER", "DONE"):
        return None
    jobs = running_jobs(state)
    if not jobs or live_waiters(work):
        return None
    return (
        f"{len(jobs)} job(s) are still running ({', '.join(jobs)}) and nothing is waiting on them. "
        "Start `flagmega opt wait --any` as a background command before ending the turn, "
        "so a finished job wakes you"
    )


def _python() -> str:
    return os.environ.get(PYTHON_ENV, "").strip() or sys.executable


def _brief_environment() -> dict[str, str]:
    """The hook's environment with this checkout's ``src`` first on ``PYTHONPATH``."""

    environment = dict(os.environ)
    source = Path(__file__).resolve().parents[2]
    if (source / "flagmega" / "__init__.py").is_file():
        paths = [str(source), *filter(None, environment.get("PYTHONPATH", "").split(os.pathsep))]
        environment["PYTHONPATH"] = os.pathsep.join(dict.fromkeys(paths))
    return environment


def _full_brief(work: Path) -> str | None:
    try:
        completed = subprocess.run(
            [_python(), "-m", "flagmega", "opt", "brief", "--hook", "--work-dir", str(work)],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
            env=_brief_environment(),
        )
    except (OSError, subprocess.SubprocessError):
        return None
    text = completed.stdout.strip()
    return text if completed.returncode == 0 and text else None


def _short_brief(work: Path, state: Mapping[str, Any] | None) -> str:
    if state is None:
        return f"[flagmega opt] task at {work} — BASELINE\nnext: run `flagmega opt brief`"
    where = str(state.get("phase") or "?")
    if state.get("stage"):
        where += f" / {state['stage']}"
    loop = state.get("loop")
    if isinstance(loop, Mapping) and loop.get("id"):
        where += f" (loop {loop['id']})"
    lines = [f"[flagmega opt] {state.get('task')} — {where}"]
    jobs = running_jobs(state)
    if jobs:
        lines.append("jobs: " + ", ".join(jobs))
    lines.append("next: run `flagmega opt brief` for the next action")
    return "\n".join(lines)


def context(payload: Mapping[str, Any], work: Path | None = None) -> str | None:
    work = work if work is not None else find_work_dir(payload.get("cwd") or None)
    state = read_state(work) if work is not None else None
    if work is not None and (worker_job := active_worker_job(work, state)):
        return (
            f"[flagmega opt worker] job {worker_job} in {work}: execute your assigned task directly and "
            "write $FLAGMEGA_JOB_DIR/result.json; do not call orchestrator `flagmega opt` commands."
        )
    if work is None or not is_active(work, state):
        return None
    brief = _full_brief(work) or _short_brief(work, state)
    return f"{CONTRACT}\nwork dir: {work}\n{brief}"


def _payload(stream: Iterable[str]) -> dict[str, Any]:
    try:
        data = json.loads("".join(stream) or "{}")
    except ValueError:
        return {}
    return data if isinstance(data, dict) else {}


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    command = args[0] if args else ""
    try:
        payload = _payload(sys.stdin) if not sys.stdin.isatty() else {}
        if command == "context":
            text = context(payload)
            if text:
                print(text)
            return ALLOW
        if command in ("guard", "stop"):
            # A malformed payload arrives as `{}`; it must not block a turn
            # based on whatever the cwd happens to hold.
            if command == "stop" and not payload:
                return ALLOW
            reason = guard(payload) if command == "guard" else stop(payload)
            if reason:
                print(f"flagmega opt: {reason}", file=sys.stderr)
                return BLOCK
            return ALLOW
    except Exception:  # noqa: BLE001 - a hook must never break the session
        return ALLOW
    return ALLOW


if __name__ == "__main__":
    raise SystemExit(main())
