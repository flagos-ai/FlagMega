# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Codex CLI worker execution driver."""

from __future__ import annotations

import json
import os
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from flagmega.optimize.core.errors import TaskError
from flagmega.optimize.workers.records import _read_json, job_dir, log_records, valid_job_id

_CODEX_THREAD_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}$")


def codex_binary() -> str:
    return os.environ.get("FLAGMEGA_CODEX_BIN") or "codex"


def _thread_from_event(event: Mapping[str, Any]) -> str | None:
    value = event.get("thread_id")
    return value if (
        event.get("type") == "thread.started" and isinstance(value, str) and _CODEX_THREAD_ID.fullmatch(value)
    ) else None


def codex_thread_id(directory: Path, done: Mapping[str, Any]) -> str | None:
    value = done.get("codex_thread_id")
    if isinstance(value, str) and _CODEX_THREAD_ID.fullmatch(value):
        return value
    return next(
        (thread for _, event in log_records(directory / "log.txt")
         if event and (thread := _thread_from_event(event))),
        None,
    )


class CodexWorkerDriver:
    """Execute optimization prompts via ``codex exec`` / ``codex exec resume``."""

    name = "codex"
    uses_stdin_prompt = True

    def validate_inputs(self, *, prompt_text: str, argv: Sequence[str]) -> None:
        del argv
        if not prompt_text.strip():
            raise TaskError("a codex job needs a prompt (--prompt or --prompt-file)")

    def resolve_resume(self, work: Path, resume_job: str) -> tuple[str | None, dict[str, Any]]:
        if not valid_job_id(resume_job):
            raise TaskError(f"invalid previous job id {resume_job!r}")
        directory = job_dir(work, resume_job)
        command = _read_json(directory / "command.json")
        if not command or command.get("action") != self.name:
            raise TaskError(f"previous job {resume_job!r} is not a recorded Codex job")
        thread = codex_thread_id(directory, _read_json(directory / "done.json") or {})
        if not thread:
            raise TaskError(f"previous Codex job {resume_job!r} has no recorded thread_id")
        return thread, command

    def resolve_sandbox(self, sandbox: str | None, default_sandbox: str) -> str:
        if sandbox is not None:
            return sandbox
        return os.environ.get("FLAGMEGA_CODEX_SANDBOX") or default_sandbox

    def build_argv(
        self,
        *,
        binary_override: str | None,
        root: Path,
        directory: Path,
        model: str,
        effort: str,
        sandbox: str,
        thread: str | None,
        argv: Sequence[str],
    ) -> list[str]:
        del argv
        codex = binary_override or codex_binary()
        config = ["-m", model, "-c", f"model_reasoning_effort={effort}"]
        output = ["--json", "-o", str(directory / "last.md")]
        if thread:
            config += ["-c", f"sandbox_mode={json.dumps(sandbox)}"]
            if sandbox == "workspace-write":
                config += ["-c", f"sandbox_workspace_write.writable_roots={json.dumps([str(directory)])}"]
            return [codex, "exec", "resume", thread, *config, *output, "-"]
        return [codex, "exec", "-C", str(root), *config, "-s", sandbox, "--add-dir", str(directory), *output]

    def on_complete_record(self, directory: Path, done: dict[str, Any]) -> None:
        if thread := codex_thread_id(directory, done):
            done["codex_thread_id"] = thread

    def validate_result_file(self, result_path: Path, status: str, error: str) -> tuple[str, str, bool | None]:
        result_ok = None
        if result_path.is_file():
            try:
                result = json.loads(result_path.read_text(encoding="utf-8"))
                if not isinstance(result, dict):
                    raise ValueError("result.json must be a JSON object")
                reported = result.get("status")
                if reported != "succeeded":
                    raise ValueError(f'a codex result.json must report "status": "succeeded", not {reported!r}')
                result_ok = True
            except (OSError, json.JSONDecodeError, ValueError) as exception:
                result_ok = False
                if status == "succeeded":
                    status = "failed"
                    error = f"invalid result.json: {exception}"
        elif status == "succeeded":
            status = "failed"
            error = "the codex job did not write result.json"
        return status, error, result_ok


__all__ = ["CodexWorkerDriver", "codex_binary", "codex_thread_id"]
