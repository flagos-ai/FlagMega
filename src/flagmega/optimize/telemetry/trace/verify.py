# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Validate saved data against its publication or artifact contract."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from flagmega.optimize.core.errors import StateError


def verify_kernel_trace(
    pin: Any,
    *,
    job_directory: str | Path,
    kernel: str,
    artifact: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Re-check the pinned file and return its normalized document.

    The pin is only as the bytes it names, so verification re-hashes
    the file, re-validates the document, and checks that the pin, the file, and
    the caller all describe the same kernel, artifact, window, and launches.
    """

    from flagmega.optimize.telemetry.trace.schema import _require, normalize_kernel_trace, normalize_pin

    pin = normalize_pin(pin)
    path = Path(pin["path"])
    directory = Path(job_directory).resolve()
    _require(
        path.resolve().is_relative_to(directory),
        f"{path}: the kernel trace must be written inside the job directory {directory}",
    )
    _require(path.is_file(), f"{path}: the pinned kernel trace is missing")
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    _require(
        actual == pin["sha256"],
        f"{path}: its sha256 is {actual[:12]}, not {pin['sha256'][:12]}; "
        "the kernel trace changed since capture",
    )
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise StateError(f"{path}: the pinned kernel trace is not JSON: {error}") from error
    document = normalize_kernel_trace(document)

    _require(pin["kernel"] == kernel, f"the kernel trace names kernel {pin['kernel']!r}, not {kernel!r}")
    _require(document["kernel"] == kernel, f"{path}: the document names kernel {document['kernel']!r}")
    _require(document["programs"] == pin["programs"], f"{path}: the program list changed since capture")
    _require(document["window_ns"] == pin["window_ns"], f"{path}: the window changed since capture")
    _require(document["created_at"] == pin["captured_at"], f"{path}: the capture time changed")
    launches = sum(
        len(lane["intervals"]) for panel in document["panels"] for lane in panel["lanes"]
    )
    _require(launches == pin["launches"], f"{path}: it holds {launches} launches, not {pin['launches']}")
    _require(
        document["artifact"] == pin["artifact"],
        f"{path}: the artifact pin changed since capture",
    )
    if artifact is not None:
        recorded = document["artifact"]
        _require(
            Path(recorded["path"]).resolve() == Path(str(artifact.get("path") or "")).resolve()
            and recorded["sha256"] == artifact.get("sha256"),
            f"{path}: the kernel trace recorded a different artifact "
            f"({recorded['sha256'][:12]}) than the one it is compared with",
        )
    return document
