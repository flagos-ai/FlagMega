# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Direct shell/command worker execution driver."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from flagmega.optimize.core.errors import TaskError


class CommandWorkerDriver:
    """Execute explicit shell/argv commands directly inside a job worktree."""

    name = "command"
    uses_stdin_prompt = False

    def validate_inputs(self, *, prompt_text: str, argv: Sequence[str]) -> None:
        del prompt_text
        if not argv:
            raise TaskError("a command job needs its argv after `--`")

    def resolve_resume(self, work: Path, resume_job: str) -> tuple[str | None, dict[str, Any]]:
        del work, resume_job
        raise TaskError("--resume-job requires a Codex job")

    def resolve_sandbox(self, sandbox: str | None, default_sandbox: str) -> str:
        return default_sandbox if sandbox is None else sandbox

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
        del binary_override, root, directory, model, effort, sandbox, thread
        return [str(part) for part in argv]

    def on_complete_record(self, directory: Path, done: dict[str, Any]) -> None:
        del directory, done

    def validate_result_file(self, result_path: Path, status: str, error: str) -> tuple[str, str, bool | None]:
        result_ok = None
        if result_path.is_file():
            try:
                result = json.loads(result_path.read_text(encoding="utf-8"))
                if not isinstance(result, dict):
                    raise ValueError("result.json must be a JSON object")
                reported = result.get("status")
                if reported in ("failed", "cancelled") and status == "succeeded":
                    status = "failed"
                    error = f"the job reported {reported!r} in result.json"
                result_ok = True
            except (OSError, json.JSONDecodeError, ValueError) as exception:
                result_ok = False
                if status == "succeeded":
                    status = "failed"
                    error = f"invalid result.json: {exception}"
        return status, error, result_ok


__all__ = ["CommandWorkerDriver"]
