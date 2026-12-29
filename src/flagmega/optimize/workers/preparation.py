# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Validate and persist job specifications."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from flagmega.optimize import state as state_mod
from flagmega.optimize.core import clock
from flagmega.optimize.core import lease as resources
from flagmega.optimize.core.errors import TaskError
from flagmega.optimize.workers.drivers import worker_driver_for
from flagmega.optimize.workers.records import (
    _JOB_ID,
    DEFAULT_EFFORT,
    DEFAULT_MODEL,
    DEFAULT_SANDBOX,
    JOB_SCHEMA,
    _write_json,
    job_dir,
    new_job_id,
    valid_job_id,
)


def prepare(
    work_dir: str | Path,
    *,
    action: str,
    label: str = "",
    prompt: str = "",
    prompt_file: str | Path | None = None,
    argv: Sequence[str] = (),
    worktree: str | Path | None = None,
    model: str | None = None,
    effort: str | None = None,
    sandbox: str | None = None,
    gpus: Sequence[Any] = (),
    gpu_count: int = 0,
    gpu_model: str = "",
    timeout: float | None = None,
    codex: str | None = None,
    job_id: str | None = None,
    resume_job: str | None = None,
) -> str:
    """Validate, create the job directory, record the job, and return its id."""

    driver = worker_driver_for(action)
    work = Path(work_dir).resolve()
    thread, previous = driver.resolve_resume(work, resume_job) if resume_job is not None else (None, {})
    worktree = worktree or previous.get("worktree")
    model = model or previous.get("model") or DEFAULT_MODEL
    effort = effort or previous.get("effort") or DEFAULT_EFFORT
    root = Path(worktree).expanduser().resolve() if worktree else work
    if not root.is_dir():
        raise TaskError(f"worktree {root} is not a directory")
    identifier = job_id or new_job_id()
    if not valid_job_id(identifier):
        raise TaskError(f"job id {identifier!r} must match {_JOB_ID.pattern}")
    if gpus and gpu_count:
        raise TaskError("pass explicit GPUs or a GPU count, not both")
    if gpu_count < 0:
        raise TaskError("the GPU count must be >= 0")

    text = str(prompt or "")
    if prompt_file is not None:
        source = Path(prompt_file)
        if not source.is_file():
            raise TaskError(f"prompt file {source} does not exist")
        text = source.read_text(encoding="utf-8")
    driver.validate_inputs(prompt_text=text, argv=argv)

    # Reserve the job slot under the state lock before touching the disk, so a
    # refused job leaves nothing behind and concurrent dispatches cannot exceed
    # ``max_parallel_jobs``.
    with state_mod._locked(work):
        directory = job_dir(work, identifier)
        if directory.exists():
            raise TaskError(f"job {identifier!r} already exists at {directory}")
        state_mod._apply_event_locked(
            work,
            {
                "type": "record_job",
                "job_id": identifier,
                "action": action,
                "label": label,
                "job_file": str(directory),
                "log": str(directory / "log.txt"),
                "worktree": str(root),
            },
            clock.utcnow(),
        )
    directory.mkdir(parents=True, exist_ok=True)
    text_path = directory / "prompt.md"
    text_path.write_text(text, encoding="utf-8")

    resolved_sandbox = driver.resolve_sandbox(sandbox, DEFAULT_SANDBOX)
    command = driver.build_argv(
        binary_override=codex,
        root=root,
        directory=directory,
        model=model,
        effort=effort,
        sandbox=resolved_sandbox,
        thread=thread,
        argv=argv,
    )

    document = {
        "schema": JOB_SCHEMA,
        "job_id": identifier,
        "action": action,
        "label": label,
        "argv": command,
        "prompt": str(text_path),
        "worktree": str(root),
        "model": model,
        "effort": effort,
        "sandbox": resolved_sandbox,
        "gpus": [resources.as_device(gpu) for gpu in gpus],
        "gpu_count": int(gpu_count),
        "gpu_model": gpu_model,
        "timeout": timeout,
        "created_at": clock.utcnow(),
    }
    if resume_job is not None:
        document["resume_job"] = resume_job
    _write_json(directory / "command.json", document)
    return identifier
