# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Ascend NPU device discovery provider for optimization leases."""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

from flagmega.optimize.core.discovery.nvidia.probe import query_cli

_VDIE_ID = re.compile(r"[0-9a-f]{8}(?:\s+[0-9a-f]{8}){4}")


def _smi_fields(text: str) -> dict[str, str]:
    return {
        key.strip(): value.strip()
        for key, colon, value in (line.partition(":") for line in text.splitlines())
        if colon
    }


def detect_ascend_devices(argv: Sequence[str] | None = None) -> list[dict[str, Any]]:
    command = list(argv) if argv is not None else ["npu-smi"]
    devices: list[dict[str, Any]] = []
    for line in query_cli([*command, "info", "-m"]).splitlines():
        columns = line.split(maxsplit=4)
        if len(columns) != 5 or columns[2] == "-" or columns[4].lower() == "mcu":
            continue
        card, chip, logic_id, phy_id, chip_name = columns
        if not all(value.isdecimal() for value in (card, chip, logic_id, phy_id)):
            continue
        selector = ["-i", card, "-c", chip]
        board = _smi_fields(query_cli([*command, "info", "-t", "board", *selector]))
        identity = board.get("VDie ID", "").lower()
        if not _VDIE_ID.fullmatch(identity):
            # A partial scan must never offer a different lease for this die.
            continue
        vdie = "".join(identity.split())
        if not vdie.strip("0"):
            continue
        memory = _smi_fields(query_cli([*command, "info", "-t", "memory", *selector]))
        name = board.get("Chip Name") or chip_name
        model = board.get("NPU Name")
        if model and model.upper() != "NA" and model.lower() != name.lower():
            name = model if model.lower().startswith("ascend") else f"{name}_{model}"
        capacity = memory.get("HBM Capacity(MB)", "")
        devices.append({
            "index": int(logic_id),
            "name": name,
            "memory_mib": float(capacity) if re.fullmatch(r"\d+(?:\.\d+)?", capacity) else 0.0,
            "uuid": f"ascend-{vdie}-phy-{int(phy_id)}",
            "vendor": "ascend",
        })
    return sorted(devices, key=lambda device: device["index"])
