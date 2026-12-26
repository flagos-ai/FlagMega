# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""The frozen optimization contract.

The contract is written as ``<work>/.local/optimize/task.yaml`` for new runs and
frozen to ``task.frozen.yaml`` plus a canonical SHA-256. Every gate reads the
frozen copy, so editing the working draft cannot silently move a gate.

``init`` writes a draft with a small number of ``ASK`` placeholders; the
orchestrator asks the user those questions and records the answers, and
``--apply`` freezes the result.  A contract that still contains ``ASK`` or
``USER_SUPPLIED`` is refused rather than guessed.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml

from flagmega.optimize import hook
from flagmega.optimize.errors import TaskError

try:
    import fcntl
except ImportError:
    fcntl = None
from flagmega.optimize.task_validation import DEVICE_VENDORS as DEVICE_VENDORS
from flagmega.optimize.task_validation import METRIC_DIRECTIONS as METRIC_DIRECTIONS
from flagmega.optimize.task_validation import VERIFIER_MODES as VERIFIER_MODES
from flagmega.optimize.task_validation import WORKLOAD_MODES as WORKLOAD_MODES
from flagmega.optimize.task_validation import unresolved_paths as unresolved_paths
from flagmega.optimize.task_validation import validate_task as validate_task

TASK_SCHEMA = "flagmega.optimize.task/v1"


ASK = "ASK"


USER_SUPPLIED = "USER_SUPPLIED"


TASK_FILE = "task.yaml"


FROZEN_FILE = "task.frozen.yaml"


FROZEN_SHA_FILE = "task.frozen.sha256"


EXAMPLE_FILE = Path(__file__).with_name("assets") / "task.example.yaml"


def canonical_json(task: Mapping[str, Any]) -> str:
    """The exact bytes the frozen SHA-256 binds (stable across YAML layout)."""

    return json.dumps(task, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def task_sha256(task: Mapping[str, Any]) -> str:
    return hashlib.sha256(canonical_json(task).encode("utf-8")).hexdigest()


def optimize_dir(work_dir: os.PathLike[str] | str) -> Path:
    return hook.optimize_dir(Path(work_dir))


_PUBLICATION_IGNORE = (b"/artifacts/**/*.py", b"/figures/**/*.json")


_LOCAL_IGNORE = ("/" + hook.LOCAL_DIR_NAME).encode()


def _append_gitignore(work: Path, entries: tuple[bytes, ...]) -> None:
    with (work / ".gitignore").open("a+b") as ignore:
        if fcntl is not None:
            fcntl.flock(ignore, fcntl.LOCK_EX)
        ignore.seek(0)
        content = ignore.read()
        existing = set(content.splitlines())
        missing = [entry for entry in entries if entry not in existing]
        if missing:
            newline = b"\n" if content and not content.endswith(b"\n") else b""
            ignore.write(newline + b"\n".join(missing) + b"\n")


def ignore_local_dir(work: Path) -> None:
    _append_gitignore(work, (_LOCAL_IGNORE,))


def prepare_local_layout(work: Path, run: Path) -> None:
    """Create the ignored run directories and the roots for curated output."""

    try:
        work.mkdir(parents=True, exist_ok=True)
        _append_gitignore(work, (_LOCAL_IGNORE, *_PUBLICATION_IGNORE))
        cache = work / hook.LOCAL_DIR_NAME / "cache"
        directories = (
            *(run / name for name in ("state", "jobs", "figures", "plans", "briefs", "cache", "artifacts")),
            cache / "rdata-cache", cache / "triton-seed",
            work / "figures", work / "artifacts", work / "benchmark" / "kernels",
        )
        for directory in directories:
            directory.mkdir(parents=True, exist_ok=True)
        with (work / "artifacts" / ".gitkeep").open("ab"):
            pass
    except OSError as error:
        raise TaskError(f"{work}: cannot prepare the optimization work directory: {error}") from error


def task_path(work_dir: os.PathLike[str] | str) -> Path:
    return optimize_dir(work_dir) / TASK_FILE


def frozen_path(work_dir: os.PathLike[str] | str) -> Path:
    return optimize_dir(work_dir) / FROZEN_FILE


def frozen_sha_path(work_dir: os.PathLike[str] | str) -> Path:
    return optimize_dir(work_dir) / FROZEN_SHA_FILE


def _read_yaml(path: Path) -> Any:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as error:
        raise TaskError(f"{path}: cannot read task contract: {error}") from error
    try:
        return yaml.safe_load(text)
    except yaml.YAMLError as error:
        raise TaskError(f"{path}: invalid YAML: {error}") from error


def load_task(path: os.PathLike[str] | str) -> dict[str, Any]:
    """Load and validate a working task contract."""

    document_path = Path(path)
    return validate_task(_read_yaml(document_path))


def atomic_write_text(path: Path, text: str) -> None:
    """Replace ``path`` with ``text`` without ever exposing a partial file."""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def _dump_yaml(task: Mapping[str, Any]) -> str:
    return yaml.safe_dump(dict(task), sort_keys=True, allow_unicode=True, default_flow_style=False, width=100)


def freeze_task(work_dir: os.PathLike[str] | str) -> dict[str, Any]:
    """Validate the working contract and freeze it for every gate."""

    task = load_task(task_path(work_dir))
    unresolved = unresolved_paths(task)
    if unresolved:
        raise TaskError(
            "task contract still has open questions: " + ", ".join(unresolved)
        )
    digest = task_sha256(task)
    atomic_write_text(frozen_path(work_dir), _dump_yaml(task))
    atomic_write_text(frozen_sha_path(work_dir), digest + "\n")
    return task


def load_frozen(work_dir: os.PathLike[str] | str) -> dict[str, Any]:
    """Load the frozen contract and verify it was not edited by hand."""

    path = frozen_path(work_dir)
    if not path.is_file():
        raise TaskError(f"{path}: task contract is not frozen; run `flagmega opt init --apply`")
    task = validate_task(_read_yaml(path))
    unresolved = unresolved_paths(task)
    if unresolved:
        raise TaskError("frozen task has open questions: " + ", ".join(unresolved))
    sha_file = frozen_sha_path(work_dir)
    if not sha_file.is_file():
        raise TaskError(f"{sha_file}: frozen contract is missing its sha256")
    expected = sha_file.read_text(encoding="utf-8").split()
    actual = task_sha256(task)
    if not expected or expected[0] != actual:
        raise TaskError(
            f"{path}: frozen sha256 does not match its content; "
            "re-freeze with `flagmega opt init --apply`"
        )
    return task


def draft_changed(work_dir: os.PathLike[str] | str) -> bool:
    """True when the working draft differs from the frozen contract."""

    working = task_path(work_dir)
    frozen = frozen_path(work_dir)
    if not working.is_file() or not frozen.is_file():
        return False
    try:
        return task_sha256(load_task(working)) != task_sha256(load_frozen(work_dir))
    except TaskError:
        return True


def _deep_merge(base: dict[str, Any], answers: Mapping[str, Any]) -> dict[str, Any]:
    merged = json.loads(json.dumps(base))  # plain deep copy of YAML data
    for key, value in answers.items():
        if isinstance(value, Mapping) and isinstance(merged.get(key), Mapping):
            merged[key] = _deep_merge(dict(merged[key]), value)
        else:
            merged[key] = value
    return merged


def _default_draft(work_dir: Path) -> dict[str, Any]:
    template = _read_yaml(EXAMPLE_FILE)
    draft = dict(template)
    draft["task"] = work_dir.name or "optimize-task"
    draft["work_dir"] = "."
    return draft


def write_draft(
    work_dir: os.PathLike[str] | str,
    *,
    answers: Mapping[str, Any] | None = None,
    force: bool = False,
) -> Path:
    """Write the run's ``task.yaml`` with the smallest useful set of questions."""

    root = Path(work_dir)
    path = task_path(root)
    if path.exists() and not force:
        raise TaskError(f"{path}: task contract already exists; pass --force to rewrite it")
    draft = _default_draft(root)
    if answers:
        draft = _deep_merge(draft, answers)
    _resolve_target(draft, answers or {})
    validate_task(draft)
    header = (
        "# FlagMega optimization task contract.\n"
        "# Fill every ASK/USER_SUPPLIED value, then run `flagmega opt init --apply`.\n"
        "# Gates read the frozen contract in `task.frozen.yaml`.\n"
    )
    atomic_write_text(path, header + _dump_yaml(draft))
    return path


def read_draft(work_dir: os.PathLike[str] | str) -> dict[str, Any]:
    return validate_task(_read_yaml(task_path(work_dir)))


def apply_answers(
    work_dir: os.PathLike[str] | str,
    answers: Mapping[str, Any],
) -> Path:
    """Merge answers into the existing draft and rewrite it."""

    path = task_path(work_dir)
    current = read_draft(work_dir) if path.exists() else _default_draft(Path(work_dir))
    merged = _deep_merge(current, answers)
    _resolve_target(merged, answers)
    validate_task(merged)
    atomic_write_text(path, _dump_yaml(merged))
    return path


def _resolve_target(draft: dict[str, Any], answers: Mapping[str, Any]) -> None:
    """A single target answers both the goal and the stop condition.

    An answered ``goal.target`` also moves ``stop.target_metric`` unless the
    same answers set the stop target themselves (validation then insists the
    two agree).
    """

    goal = draft.get("goal")
    stop = draft.get("stop")
    if not isinstance(goal, dict) or not isinstance(stop, dict):
        return
    target = goal.get("target")
    if type(target) not in (int, float):
        return
    answered_goal = isinstance(answers.get("goal"), Mapping) and "target" in answers["goal"]
    answered_stop = isinstance(answers.get("stop"), Mapping) and "target_metric" in answers["stop"]
    if stop.get("target_metric") in (None, ASK) or (answered_goal and not answered_stop):
        stop["target_metric"] = target


def discover_work_dir(start: os.PathLike[str] | str | None = None) -> Path | None:
    """``$FLAGMEGA_OPT_WORK_DIR``, else the nearest directory above ``start`` with a task.

    The hooks use the same function, so the CLI and the hooks always agree on
    which run they are looking at.
    """

    return hook.find_work_dir(start)
