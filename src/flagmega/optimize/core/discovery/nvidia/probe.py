# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""NVIDIA device discovery provider for optimization leases."""

from __future__ import annotations

import subprocess
from collections.abc import Sequence
from typing import Any

NVIDIA_SMI = "nvidia-smi"
QUERY = "index,name,memory.total,uuid"


def query_cli(command: Sequence[str]) -> str:
    try:
        completed = subprocess.run(
            command, capture_output=True, text=True, timeout=10, check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    return completed.stdout if completed.returncode == 0 else ""


def parse_devices(text: str) -> list[dict[str, Any]]:
    """Parse ``nvidia-smi --format=csv,noheader,nounits`` index,name,memory[,uuid] rows."""

    devices: list[dict[str, Any]] = []
    for line in text.splitlines():
        row = line.strip()
        if not row:
            continue
        parts = [part.strip() for part in row.split(",")]
        if len(parts) < 3:
            continue
        try:
            index = int(parts[0])
            memory = float(parts[2])
        except ValueError:
            continue
        device: dict[str, Any] = {"index": index, "name": parts[1], "memory_mib": memory}
        if len(parts) >= 4 and parts[3]:
            device["uuid"] = parts[3]
        devices.append(device)
    return devices


def detect_nvidia_devices(argv: Sequence[str] | None = None) -> list[dict[str, Any]]:
    command = list(argv) if argv is not None else [NVIDIA_SMI]
    return parse_devices(query_cli([*command, f"--query-gpu={QUERY}", "--format=csv,noheader,nounits"]))
