# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""The run state machine behind ``flagmega opt``.

``optimize/state/events.jsonl`` is the append-only history and the source of
truth; ``run.json`` is a snapshot of it.  Every mutation goes through
:func:`apply_event`, which takes an exclusive ``flock``, refuses transitions
that are illegal for the recorded phase and stage, appends and fsyncs the
event, and only then rewrites the snapshot.  A snapshot that lags the log is
repaired by replaying the missing events, so a crash between the two writes
loses nothing and never leaves a transition without its event.
"""

from __future__ import annotations

import copy
import json
import os
import tempfile
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from flagmega.optimize import clock, hook
from flagmega.optimize.errors import StateError, TaskError
from flagmega.optimize.task import (
    atomic_write_text,
    freeze_task,
    frozen_path,
    load_frozen,
    load_task,
    optimize_dir,
    task_path,
    task_sha256,
)

try:
    import fcntl
except ImportError:
    fcntl = None
from flagmega.optimize.run_state.analysis import _open_findings as _open_findings
from flagmega.optimize.run_state.analysis import _record_analysis
from flagmega.optimize.run_state.analysis import analysis_artifact_digest as analysis_artifact_digest
from flagmega.optimize.run_state.analysis import analysis_current as analysis_current
from flagmega.optimize.run_state.analysis import analysis_problems as analysis_problems
from flagmega.optimize.run_state.analysis import analysis_ready as analysis_ready
from flagmega.optimize.run_state.analysis import analysis_rulesets as analysis_rulesets
from flagmega.optimize.run_state.analysis import best_artifact_digest as best_artifact_digest
from flagmega.optimize.run_state.analysis import figures_digest as figures_digest
from flagmega.optimize.run_state.analysis import figures_manifest as figures_manifest
from flagmega.optimize.run_state.analysis import figures_problems as figures_problems
from flagmega.optimize.run_state.analysis import open_findings as open_findings
from flagmega.optimize.run_state.evidence import (
    _publish_artifact,
    _record_artifact,
    _record_gate,
    _record_kernel_trace,
    _record_profile,
)
from flagmega.optimize.run_state.interaction import _block, _finish, _record_report, _unblock, _waive_gate
from flagmega.optimize.run_state.jobs import (
    _job_finished,
    _job_launched,
    _record_job,
    _set_parallel_jobs,
    _verify_measurement,
)
from flagmega.optimize.run_state.loops import (
    _advance_stage,
    _close_loop,
    _replan,
    _start_attempt,
    _start_loop,
    _start_stage1,
)
from flagmega.optimize.run_state.measurements import _record_measurement
from flagmega.optimize.run_state.measurements import attach_timing_evidence as attach_timing_evidence
from flagmega.optimize.run_state.measurements import normalize_measurement as normalize_measurement
from flagmega.optimize.run_state.plan import _plan_sota as _plan_sota
from flagmega.optimize.run_state.plan import _record_plan
from flagmega.optimize.run_state.schema import _BLOCKED_EVENTS, _DONE_EVENTS, _LOG, _mapping, _nonempty, _require
from flagmega.optimize.run_state.schema import _IDENTIFIER as _IDENTIFIER
from flagmega.optimize.run_state.schema import _PLAN_KERNEL_KEYS as _PLAN_KERNEL_KEYS
from flagmega.optimize.run_state.schema import EVENT_SCHEMA as EVENT_SCHEMA
from flagmega.optimize.run_state.schema import JOB_STATUSES as JOB_STATUSES
from flagmega.optimize.run_state.schema import KERNEL_STATUSES as KERNEL_STATUSES
from flagmega.optimize.run_state.schema import MEASUREMENT_KINDS as MEASUREMENT_KINDS
from flagmega.optimize.run_state.schema import MEASUREMENT_STATUSES as MEASUREMENT_STATUSES
from flagmega.optimize.run_state.schema import PHASES as PHASES
from flagmega.optimize.run_state.schema import STAGES as STAGES
from flagmega.optimize.run_state.schema import STATE_SCHEMA as STATE_SCHEMA
from flagmega.optimize.run_state.schema import STOP_VERDICTS as STOP_VERDICTS
from flagmega.optimize.run_state.schema import new_state as new_state


def state_dir(work_dir: str | Path) -> Path:
    return optimize_dir(work_dir) / "state"


def state_path(work_dir: str | Path) -> Path:
    return state_dir(work_dir) / "run.json"


def events_path(work_dir: str | Path) -> Path:
    return state_dir(work_dir) / "events.jsonl"


def lock_path(work_dir: str | Path) -> Path:
    return state_dir(work_dir) / "lock"


@contextmanager
def _locked(work_dir: str | Path) -> Iterator[None]:
    path = lock_path(work_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        if fcntl is not None:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        yield


def _noop(state: dict[str, Any], event: Mapping[str, Any], now: str) -> None:
    return None


_HANDLERS = {
    "task_frozen": _noop,
    "start_stage1": _start_stage1,
    "record_measurement": _record_measurement,
    "record_profile": _record_profile,
    "record_analysis": _record_analysis,
    "record_plan": _record_plan,
    "replan": _replan,
    "start_loop": _start_loop,
    "start_attempt": _start_attempt,
    "advance_stage": _advance_stage,
    "close_loop": _close_loop,
    "block": _block,
    "unblock": _unblock,
    "waive_gate": _waive_gate,
    "finish": _finish,
    "record_report": _record_report,
    "record_kernel_trace": _record_kernel_trace,
    "record_artifact": _record_artifact,
    "publish_artifact": _publish_artifact,
    "record_gate": _record_gate,
    "set_parallel_jobs": _set_parallel_jobs,
    "record_job": _record_job,
    "job_launched": _job_launched,
    "job_finished": _job_finished,
    "verify_measurement": _verify_measurement,
}


def transition(
    state: Mapping[str, Any],
    event: Mapping[str, Any],
    now: str | None = None,
) -> dict[str, Any]:
    """Return the state after ``event``; raise ``StateError`` when illegal."""

    at = now or clock.utcnow()
    document = _mapping(event, "event")
    kind = _nonempty(document.get("type"), "event.type")
    handler = _HANDLERS.get(kind)
    if handler is None:
        raise StateError(f"unknown event type {kind!r}")
    phase = state.get("phase")
    if phase == "BLOCKED_USER" and kind not in _BLOCKED_EVENTS:
        origin = state.get("blocked_from") or {}
        raise StateError(
            f"the run is waiting on the user ({origin.get('question', 'open question')}); "
            "answer it with `opt unblock --answer ...` before any workflow step"
        )
    if phase == "DONE" and kind not in _DONE_EVENTS:
        raise StateError(f"the run is finished; {kind} is not accepted")
    new = copy.deepcopy(dict(state))
    handler(new, document, at)
    new["updated_at"] = at
    return new


def read_events(work_dir: str | Path) -> list[dict[str, Any]]:
    path = events_path(work_dir)
    if not path.is_file():
        return []
    records = []
    for number, line in enumerate(path.read_text(encoding="utf-8").split("\n"), start=1):
        if not line.strip():
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError as error:
            raise StateError(f"{path}:{number}: corrupt event record: {error}") from error
    return records


def _replay(state: dict[str, Any], events: list[dict[str, Any]]) -> dict[str, Any]:
    """Apply logged events the snapshot has not seen yet."""

    revision = int(state.get("revision", 0))
    for record in events:
        if int(record.get("revision", -1)) <= revision:
            continue
        _require(
            int(record["revision"]) == revision + 1,
            f"event log skips from revision {revision} to {record['revision']}",
        )
        state = transition(state, record["event"], record["at"])
        revision += 1
        state["revision"] = revision
    return state


def _read_snapshot(work_dir: str | Path) -> dict[str, Any] | None:
    path = state_path(work_dir)
    if not path.is_file():
        return None
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise StateError(f"{path}: cannot read run state: {error}") from error
    _require(
        isinstance(state, dict) and state.get("schema") == STATE_SCHEMA,
        f"{path}: not a {STATE_SCHEMA} run state",
    )
    return state


def load_state(work_dir: str | Path) -> dict[str, Any] | None:
    """The current run state, including events the snapshot has not caught up on."""

    state = _read_snapshot(work_dir)
    if state is None:
        return None
    return _replay(state, read_events(work_dir))


def _write_project_pointer(work_dir: str | Path) -> None:
    """Publish the frozen run's location independently of its evidence."""

    try:
        if not frozen_path(work_dir).is_file():
            return
        work = Path(work_dir).resolve()
        for project in (work, *work.parents):
            if (project / ".git").is_dir():
                break
        else:
            return
        pointer = project / hook.POINTER_FILE
        pointer.parent.mkdir(parents=True, exist_ok=True)
        payload = {"schema": hook.POINTER_SCHEMA, "work_dir": str(work)}
        # Different runs in one project hold different state locks.
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=pointer.parent, prefix=f".{pointer.name}.",
                suffix=".tmp", delete=False,
            ) as stream:
                temporary = Path(stream.name)
                json.dump(payload, stream)
                stream.write("\n")
            os.replace(temporary, pointer)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
    except OSError as error:
        _LOG.warning("cannot publish the project pointer for %s: %s", work_dir, error)


def _save_state(work_dir: str | Path, state: Mapping[str, Any]) -> None:
    atomic_write_text(
        state_path(work_dir),
        json.dumps(state, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
    )
    _write_project_pointer(work_dir)


def _append_event(
    work_dir: str | Path,
    event: Mapping[str, Any],
    revision: int,
    at: str,
) -> None:
    path = events_path(work_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {"schema": EVENT_SCHEMA, "revision": revision, "at": at, "event": dict(event)}
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, sort_keys=True, ensure_ascii=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def _ensure_state_locked(work_dir: str | Path, now: str) -> dict[str, Any]:
    task = load_frozen(work_dir)
    digest = task_sha256(task)
    snapshot = _read_snapshot(work_dir)
    if snapshot is not None:
        current = _replay(snapshot, read_events(work_dir))
        if current.get("task_sha256") != digest:
            raise StateError(
                "the frozen task contract changed after this run started "
                f"({str(current.get('task_sha256'))[:12]} -> {digest[:12]}); "
                "start a new run or restore the frozen contract"
            )
        if not current.get("work_dir"):
            # Runs created before the state named its directory are migrated in
            # place: the figure boundary resolves the figures from this path.
            current["work_dir"] = str(Path(work_dir).resolve())
            _save_state(work_dir, current)
        if current.get("revision") != snapshot.get("revision"):
            _save_state(work_dir, current)
        return current
    state = new_state(task, now, work_dir)
    _append_event(work_dir, {"type": "task_frozen", "sha256": digest}, state["revision"], now)
    _save_state(work_dir, state)
    return state


def ensure_state(work_dir: str | Path, now: str | None = None) -> dict[str, Any]:
    """Load the run state, creating it from the frozen contract on first use."""

    at = now or clock.utcnow()
    with _locked(work_dir):
        return _ensure_state_locked(work_dir, at)


def apply_event(
    work_dir: str | Path,
    event: Mapping[str, Any],
    now: str | None = None,
) -> dict[str, Any]:
    """Record one event and return the new state snapshot.

    The event is appended and fsynced before the snapshot is rewritten.
    """

    at = now or clock.utcnow()
    with _locked(work_dir):
        return _apply_event_locked(work_dir, event, at)


def _apply_event_locked(
    work_dir: str | Path, event: Mapping[str, Any], at: str,
) -> dict[str, Any]:
    state = _ensure_state_locked(work_dir, at)
    new = transition(state, event, at)
    new["revision"] = int(state.get("revision", 0)) + 1
    _append_event(work_dir, event, new["revision"], at)
    _save_state(work_dir, new)
    return new


def freeze_contract(work_dir: str | Path) -> dict[str, Any]:
    """Freeze ``task.yaml`` unless that would change the contract of a live run."""

    with _locked(work_dir):
        snapshot = _read_snapshot(work_dir)
        if snapshot is not None:
            draft = load_task(task_path(work_dir))
            digest = task_sha256(draft)
            if digest != snapshot.get("task_sha256"):
                raise TaskError(
                    "a run already uses the frozen contract "
                    f"{str(snapshot.get('task_sha256'))[:12]}; the draft ({digest[:12]}) would change it. "
                    "Start a new work directory for a new contract."
                )
            if frozen_path(work_dir).is_file():
                task = load_frozen(work_dir)
                _write_project_pointer(work_dir)
                return task
        task = freeze_task(work_dir)
        _write_project_pointer(work_dir)
        return task
