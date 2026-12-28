# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Schemas and validation for optimization state or profiling evidence."""

from __future__ import annotations

import copy
import logging
import math
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from flagmega.optimize.core import clock
from flagmega.optimize.core.errors import StateError
from flagmega.optimize.model.task import (
    task_sha256,
)

STATE_SCHEMA = "flagmega.optimize.run/v2"


EVENT_SCHEMA = "flagmega.optimize.event/v1"


_LOG = logging.getLogger(__name__)


PHASES = ("BASELINE", "S1", "S2", "BLOCKED_USER", "DONE")


STAGES = ("PROFILE", "GRAPH_PLAN", "KERNEL_LOOPS", "INTEGRATE", "VERIFY_MEASURE", "DECIDE")


MEASUREMENT_KINDS = ("baseline", "sota_e2e", "candidate", "sota_per_op", "kernel_result")


MEASUREMENT_STATUSES = ("provisional", "verified", "disputed")


KERNEL_STATUSES = ("open", "qualified", "measured", "no_sota")


JOB_STATUSES = ("running", "succeeded", "failed", "cancelled")


STOP_VERDICTS = ("target_met", "no_gain", "budget")


_IDENTIFIER = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")


_SHA256 = re.compile(r"^[0-9a-f]{64}$")


_MEASUREMENT_KEYS = {
    "id",
    "kind",
    "metric",
    "value",
    "statistic",
    "unit",
    "boundary",
    "hardware",
    "software",
    "precision",
    "workload",
    "runs",
    "runs_document",
    "runs_ms",
    "status",
    "at",
    "note",
    "candidate_id",
    "kernel",
    "numerics",
    "job",
    "verified_by",
    "verified_at",
    "direction",
    "artifact_sha256",
}


_PLAN_KERNEL_KEYS = {"id", "note", "sota", "no_sota", "no_sota_reason", "spec", "covers"}


#: Events a paused run still accepts: the answer itself, bookkeeping for jobs
#: that were already running, and the asynchronous verifier.
_BLOCKED_EVENTS = {
    "unblock",
    "waive_gate",
    "finish",
    "record_job",
    "job_launched",
    "job_finished",
    "verify_measurement",
    "record_gate",
}


_DONE_EVENTS = {
    "record_report",
    "record_profile",
    "record_job",
    "job_launched",
    "job_finished",
    "record_gate",
    "publish_artifact",
}


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise StateError(message)


def _nonempty(value: Any, name: str) -> str:
    _require(isinstance(value, str) and bool(value.strip()), f"{name} must be a non-empty string")
    return value.strip()


def _identifier(value: Any, name: str) -> str:
    text = _nonempty(value, name)
    _require(bool(_IDENTIFIER.match(text)), f"{name} must match {_IDENTIFIER.pattern}")
    return text


def _flag(value: Any, name: str) -> bool:
    _require(type(value) is bool, f"{name} must be true or false")
    return bool(value)


def _number(value: Any, name: str) -> float:
    _require(
        type(value) in (int, float) and math.isfinite(value),
        f"{name} must be a finite number",
    )
    return float(value)


def _mapping(value: Any, name: str) -> Mapping[str, Any]:
    _require(isinstance(value, Mapping), f"{name} must be a mapping")
    return value


def _string_list(value: Any, name: str) -> list[str]:
    _require(isinstance(value, list), f"{name} must be a list")
    return [_nonempty(item, f"{name}[]") for item in value]


def new_state(task: Mapping[str, Any], now: str | None = None, work_dir: str | Path | None = None) -> dict[str, Any]:
    at = now or clock.utcnow()
    budgets = task["budgets"]
    policy = {
        "metric": task["metric"]["name"],
        "unit": task["metric"]["unit"],
        "boundary": task["metric"]["boundary"],
        "precision": task["model"]["precision"],
        "direction": task["metric"]["direction"],
        "ratio": float(task["goal"]["sota"]["ratio"]),
        "target": task["stop"].get("target_metric"),
        "noise_pct": float(budgets.get("noise_pct", 2.0)),
        "stage1_hours": float(budgets["stage1_hours"]),
        "stage2_hours": float(budgets["stage2_hours"]),
        "max_big_loops": int(budgets["max_big_loops"]),
        "max_attempts_per_kernel": int(budgets["max_attempts_per_kernel"]),
        "max_parallel_jobs": int(budgets.get("max_parallel_jobs", 2)),
        "no_gain_rounds": int(task["stop"]["no_gain_rounds"]),
        "max_hours": float(task["stop"]["max_hours"]),
        "verifier": task["acceptance"]["verifier"],
        "device": dict(task["device"]),
        "workload": dict(task["workload"]),
    }
    return {
        "schema": STATE_SCHEMA,
        "task": task["task"],
        "task_sha256": task_sha256(task),
        "work_dir": str(Path(work_dir).resolve()) if work_dir is not None else None,
        "revision": 0,
        "created_at": at,
        "updated_at": at,
        "phase": "BASELINE",
        "stage": None,
        "loop": None,
        "loop_seq": 0,
        "blocked_from": None,
        "policy": policy,
        "budget": {
            "big_loops": 0,
            "s1_loops": 0,
            "s2_loops": 0,
            "no_gain_rounds": 0,
            "stage1_started_at": None,
            "stage2_started_at": None,
            "stage1_extra_hours": 0.0,
            "stage2_extra_hours": 0.0,
            "paused_hours": 0.0,
            "paused_s1_hours": 0.0,
            "paused_s2_hours": 0.0,
        },
        "measurements": {
            "baseline": None,
            "sota_e2e": None,
            "best": None,
            "top": None,
            "candidates": [],
        },
        "kernels": {},
        "kernel_archive": {},
        "plan": None,
        "profile": None,
        "analysis": {
            "selection": copy.deepcopy(dict(task.get("analysis") or {})),
            "ruleset": {},
            "records": {},
            "findings": {},
        },
        "gates": {},
        "diagnostics": {},
        "waivers": {},
        "trace_waivers": [],
        "jobs": {},
        "questions": [],
        "history": [],
        "artifacts": {"loops": {}},
        "report": None,
        "stop_reason": None,
        "stop_kind": None,
    }


def _require_loop(state: Mapping[str, Any]) -> Mapping[str, Any]:
    loop = state.get("loop")
    if not isinstance(loop, Mapping):
        raise StateError("no active loop; start one first")
    return loop
