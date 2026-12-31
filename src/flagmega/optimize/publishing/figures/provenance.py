# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Shared figure destination and provenance helpers."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from itertools import pairwise
from pathlib import Path
from typing import Any

from flagmega.optimize.core import metrics as gates
from flagmega.optimize.model import task as task_mod
from flagmega.optimize.render import workspace as renderer

FIGURES_DIR = "figures"


#: Every rate figure is plotted in this unit: the state machine decides on the
#: task metric, but a reader compares runs and frameworks in tokens/s.
THROUGHPUT_METRIC = "Decode throughput"


PREFILL_THROUGHPUT_METRIC = "Prefill throughput"


THROUGHPUT_UNIT = "tokens/s"


SCENARIO_BREAKDOWN_SCHEMA = "flagmega.optimize.scenario-breakdown/v1"


PHASES = ("prefill", "decode")


def figures_dir(work_dir: str | Path) -> Path:
    return task_mod.optimize_dir(work_dir) / FIGURES_DIR


def _protected_output(target: Path) -> bool:
    """A rendered figure must never land in the run state or the job table.

    Check the requested path as its resolved location, so a symlink
    named ``optimize/state`` (or pointing into one) cannot hide the target.
    """

    for candidate in (target.absolute(), target.resolve()):
        parts = candidate.parts
        pairs = set(pairwise(parts))
        if ("optimize", "state") in pairs or ("optimize", "jobs") in pairs:
            return True
        if (
            candidate.name in ("task.yaml", "task.frozen.yaml", "task.frozen.sha256")
            and candidate.parent.name == "optimize"
        ):
            return True
    return False


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _provenance(source: Path) -> list[Mapping[str, Any]]:
    """The pins a written source records; an unreadable source pins nothing more."""

    try:
        document = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    pins = document.get("provenance") if isinstance(document, Mapping) else None
    return [pin for pin in pins or [] if isinstance(pin, Mapping)]


def _snapshot(directory: Path, state: Mapping[str, Any]) -> Path:
    payload = (json.dumps(state, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
    path = directory / "snapshots" / f"state-{_sha256(payload)[:12]}.json"
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
    return path


def _base(state: Mapping[str, Any], template_id: str, snapshot: Path, sources: Path, **values: Any) -> dict[str, Any]:
    """A source bound to ``template_id``: its kind and role come from the template, never from the caller."""

    policy = gates.policy_of(state)
    definition = json.loads(renderer.template_path(template_id).read_text(encoding="utf-8"))
    workload = policy.get("workload") or {}
    device = policy.get("device") or {}
    cohort = (
        f"{state.get('task')}: {device.get('model', '?')}, {workload.get('mode', '?')} batch "
        f"{workload.get('batch', '?')}; {policy['boundary']}"
    )
    document: dict[str, Any] = {
        "schema_version": 1,
        "synthetic": False,
        "cohort": cohort,
        "provenance": [
            {
                "path": Path("..", snapshot.relative_to(sources.parent)).as_posix(),
                "sha256": _sha256(snapshot.read_bytes()),
            }
        ],
        **values,
        "kind": definition["kind"],
        "template_binding": renderer.template_binding(template_id),
    }
    for key in ("chart_role", "group_by"):
        if key in definition:
            document[key] = definition[key]
        else:
            document.pop(key, None)
    return document
