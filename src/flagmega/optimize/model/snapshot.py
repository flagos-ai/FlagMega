# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Read-only run-state snapshot readers and figure-digest helpers."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from flagmega.optimize.core.errors import StateError, TaskError
from flagmega.optimize.core.workspace import STATE_SCHEMA, optimize_dir, state_path
from flagmega.optimize.model.task import load_frozen

_FIGURE_NEUTRAL = frozenset({"revision", "updated_at"})


def read_snapshot(work_dir: str | Path) -> dict[str, Any] | None:
    """Read the persisted ``run.json`` snapshot without invoking transition replay."""

    path = state_path(work_dir)
    if not path.is_file():
        return None
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise StateError(f"{path}: cannot read run state: {error}") from error
    if not isinstance(state, dict) or state.get("schema") != STATE_SCHEMA:
        raise StateError(f"{path}: not a {STATE_SCHEMA} run state")
    return state


def task_device_from_snapshot(work_dir: str | Path) -> Mapping[str, Any]:
    """Return the device section from the persisted snapshot or frozen task."""

    snapshot = read_snapshot(work_dir)
    device = ((snapshot or {}).get("policy") or {}).get("device") or {}
    if not device:
        try:
            device = load_frozen(work_dir).get("device") or {}
        except TaskError:
            device = {}
    return device


def figures_digest(state: Mapping[str, Any]) -> str:
    """Deterministic digest of every state field the run's figures depend on."""

    document = {key: value for key, value in state.items() if key not in _FIGURE_NEUTRAL}
    payload = json.dumps(document, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def figures_manifest(state: Mapping[str, Any]) -> Path | None:
    """The collector's manifest for this run, or ``None`` when the run predates the path."""

    root = str(state.get("work_dir") or "")
    if not root:
        return None
    return optimize_dir(root) / "figures" / "HEAD.json"


def figures_problems(state: Mapping[str, Any]) -> list[str]:
    """Why the recorded figures do not describe this state (empty when they do)."""

    manifest = figures_manifest(state)
    if manifest is None:
        return ["the run state does not name its directory; collect the figures again"]
    if not manifest.is_file():
        return ["no figures were collected for this run"]
    try:
        record = json.loads(manifest.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return [f"the figures manifest {manifest} is unreadable"]
    if not isinstance(record, Mapping):
        return [f"the figures manifest {manifest} is not an object"]
    problems: list[str] = []
    if str(record.get("digest") or "") != figures_digest(state):
        problems.append("the figures are stale: the run changed after they were collected")
    dashboard = str(record.get("dashboard") or "")
    if not dashboard or not Path(dashboard).is_file():
        problems.append(f"the figures dashboard {dashboard or '-'} is missing")
    return problems
