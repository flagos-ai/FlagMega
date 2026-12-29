# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Shared optimization command plumbing and evidence collection."""

from __future__ import annotations

import argparse
import hashlib
import json
import secrets
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from flagmega.optimize import gates
from flagmega.optimize import state as state_mod
from flagmega.optimize import workers as jobs
from flagmega.optimize.core import clock
from flagmega.optimize.core.errors import (
    ArtifactCheckError,
    TaskError,
)
from flagmega.optimize.model import task as task_mod

OPT_CLI_SCHEMA = "flagmega.optimize.cli/v1"


#: Kinds whose metric lives on the operator, not on the end-to-end workload.
KERNEL_KINDS = gates.KERNEL_KINDS


#: Seconds ``opt loop artifact`` lets ``flagmega artifact verify`` run.
VERIFY_TIMEOUT_SECONDS = 3600.0


def _root(args: argparse.Namespace) -> Path:
    """The work directory: explicit, or the nearest active one above the cwd."""

    requested = getattr(args, "work_dir", None)
    if requested:
        return Path(requested)
    found = task_mod.discover_work_dir(Path.cwd())
    if found is None:
        raise TaskError(
            "no optimize task found from the current directory; run `flagmega opt init` first"
        )
    return found


def _json_arg(value: str | None, name: str) -> dict[str, Any] | None:
    if value is None:
        return None
    text = value
    if value == "-":
        text = sys.stdin.read()
    elif value.startswith("@"):
        path = Path(value[1:])
        try:
            text = path.read_text(encoding="utf-8")
        except OSError as error:
            raise TaskError(f"{name}: cannot read {path}: {error}") from error
    elif Path(value).is_file():
        try:
            text = Path(value).read_text(encoding="utf-8")
        except OSError as error:
            raise TaskError(f"{name}: cannot read {value}: {error}") from error
    try:
        document = json.loads(text)
    except json.JSONDecodeError as error:
        raise TaskError(f"{name} is not valid JSON: {error}") from error
    if not isinstance(document, dict):
        raise TaskError(f"{name} must be a JSON object")
    return document


def _auto_id(kind: str) -> str:
    return f"{kind}-{secrets.token_hex(3)}"


def _current_state(root: Path) -> dict[str, Any]:
    """The run state, or a fresh one from the frozen contract; never written to disk."""

    state = state_mod.load_state(root)
    if state is None:
        state = state_mod.new_state(task_mod.load_frozen(root), clock.utcnow())
    return state


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _measurement(args: argparse.Namespace, frozen: dict[str, Any]) -> dict[str, Any]:
    kind = args.kind
    kernel_kind = kind in KERNEL_KINDS
    if not args.runs:
        raise TaskError(
            "record every timing run with --run (repeat it); the value is derived from the runs"
        )
    if kind in ("candidate", "kernel_result") and args.numerics is None:
        raise TaskError(f"{kind} measurements must state --numerics pass or fail")
    if kernel_kind and not args.boundary:
        raise TaskError(
            "a per-operator measurement needs --boundary describing the kernel call "
            "(shape, dtype, and what is timed)"
        )

    metric = frozen["metric"]
    name = args.metric or ("latency_ms" if kernel_kind else metric["name"])
    measurement: dict[str, Any] = {
        "id": args.id or _auto_id(kind),
        "kind": kind,
        "metric": name,
        "unit": args.unit or ("ms" if kernel_kind else metric["unit"]),
        "boundary": args.boundary or metric["boundary"],
        "hardware": args.hardware or frozen["device"]["model"],
        "status": args.status,
        "statistic": args.statistic,
        "runs": list(args.runs),
    }
    if args.value is not None:
        measurement["value"] = args.value
    if kernel_kind:
        if args.direction is None and name != "latency_ms":
            raise TaskError(f"state --direction for the per-operator metric {name!r}")
        measurement["direction"] = args.direction or "lower"
    elif args.direction:
        measurement["direction"] = args.direction
    optional = {
        "numerics": args.numerics,
        "kernel": args.kernel,
        "note": args.note,
        "software": args.software,
        "precision": args.precision,
        "workload": args.workload,
        "artifact_sha256": args.artifact_sha256,
        "job": args.job,
        "runs_document": args.runs_document,
    }
    measurement.update({key: value for key, value in optional.items() if value is not None})
    return measurement


def _verify_artifact(path: Path, timeout: float) -> dict[str, Any]:
    """Run ``flagmega artifact verify --json`` and return a compact receipt."""

    command = [sys.executable, "-m", "flagmega", "artifact", "verify", str(path), "--json"]
    try:
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            env=jobs.worker_environment(),
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as error:
        raise ArtifactCheckError(f"`flagmega artifact verify {path}` did not finish in {timeout:g}s") from error
    report: dict[str, Any] = {}
    for line in reversed(completed.stdout.strip().splitlines()):
        try:
            candidate = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(candidate, dict):
            report = candidate
            break
    error = report.get("error") if isinstance(report.get("error"), dict) else None
    message = ""
    if error is not None:
        message = f"{error.get('code')}: {error.get('message')}"
    elif completed.returncode != 0:
        message = (completed.stderr.strip().splitlines() or ["no output"])[-1]
    elif report.get("ok") is not True:
        message = "exit 0 without an ok JSON report"
    artifact = report.get("artifact") if isinstance(report.get("artifact"), dict) else {}
    buckets = artifact.get("buckets")
    has_codegen = isinstance(artifact.get("codegen"), Mapping) or (
        isinstance(buckets, list)
        and bool(buckets)
        and all(isinstance(bucket, Mapping) and isinstance(bucket.get("codegen"), Mapping) for bucket in buckets)
    )
    return {
        "command": " ".join(["flagmega", "artifact", "verify", str(path), "--json"]),
        "exit_code": completed.returncode,
        "ok": completed.returncode == 0 and report.get("ok") is True,
        "status": artifact.get("status"),
        "codegen": has_codegen,
        "semantic_hash": report.get("input_semantic_hash"),
        "error": message,
    }


def _emit(args: argparse.Namespace, data: dict[str, Any], lines: list[str]) -> None:
    payload: dict[str, Any] = {"schema": OPT_CLI_SCHEMA, "ok": True}
    payload.update(data)
    if getattr(args, "json_output", False):
        print(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False))
    else:
        for line in lines:
            print(line)
