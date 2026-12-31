# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""WorkerDriver protocol decoupling generic job scheduling from execution backends."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class WorkerDriver(Protocol):
    """Contract implemented by each optimize worker execution backend (codex, command, ...)."""

    name: str
    uses_stdin_prompt: bool

    def validate_inputs(self, *, prompt_text: str, argv: Sequence[str]) -> None: ...

    def resolve_resume(self, work: Path, resume_job: str) -> tuple[str | None, dict[str, Any]]: ...

    def resolve_sandbox(self, sandbox: str | None, default_sandbox: str) -> str: ...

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
    ) -> list[str]: ...

    def on_complete_record(self, directory: Path, done: dict[str, Any]) -> None: ...

    def validate_result_file(self, result_path: Path, status: str, error: str) -> tuple[str, str, bool | None]: ...


__all__ = ["WorkerDriver"]
