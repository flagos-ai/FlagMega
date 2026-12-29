# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Dump feature flags and their CLI spellings."""

from __future__ import annotations

import re
from enum import IntFlag


class DumpFlags(IntFlag):
    """Categories compatible with the nncase dump flag model."""

    NONE = 0
    IMPORT_OPS = 1 << 1
    PASS_IR = 1 << 2
    EGRAPH_COST = 1 << 3
    REWRITE = 1 << 4
    CALIBRATION = 1 << 5
    EVALUATOR = 1 << 6
    COMPILE = 1 << 7
    TILING = 1 << 8
    SCHEDULE = 1 << 9
    CODEGEN = 1 << 10

    # Familiar spellings for code ported from Nncase.Diagnostics.DumpFlags.
    Nothing = NONE
    ImportOps = IMPORT_OPS
    PassIR = PASS_IR
    EGraphCost = EGRAPH_COST
    Rewrite = REWRITE
    Calibration = CALIBRATION
    Evaluator = EVALUATOR
    Compile = COMPILE
    Tiling = TILING
    Schedule = SCHEDULE
    CodeGen = CODEGEN


_FLAG_NAMES = {
    "none": DumpFlags.NONE,
    "nothing": DumpFlags.NONE,
    "import-ops": DumpFlags.IMPORT_OPS,
    "pass-ir": DumpFlags.PASS_IR,
    "egraph-cost": DumpFlags.EGRAPH_COST,
    "rewrite": DumpFlags.REWRITE,
    "calibration": DumpFlags.CALIBRATION,
    "evaluator": DumpFlags.EVALUATOR,
    "compile": DumpFlags.COMPILE,
    "tiling": DumpFlags.TILING,
    "schedule": DumpFlags.SCHEDULE,
    "codegen": DumpFlags.CODEGEN,
}


_FLAG_ALIASES = {
    "importops": "import-ops",
    "passir": "pass-ir",
    "egraphcost": "egraph-cost",
}


def parse_dump_flags(value: str | DumpFlags | int | None) -> DumpFlags:
    """Parse a comma/pipe separated CLI spelling into :class:`DumpFlags`."""

    if value is None:
        return DumpFlags.NONE
    if isinstance(value, DumpFlags):
        return value
    if isinstance(value, int):
        return DumpFlags(value)
    result = DumpFlags.NONE
    names = [item.strip().lower().replace("_", "-") for item in re.split(r"[,|+]", value)]
    for name in names:
        name = _FLAG_ALIASES.get(name, name)
        if not name:
            continue
        if name == "all":
            for flag in _FLAG_NAMES.values():
                result |= flag
            continue
        try:
            result |= _FLAG_NAMES[name]
        except KeyError as error:
            available = ", ".join(sorted((*_FLAG_NAMES, "all")))
            raise ValueError(f"Unknown dump flag {name!r}; available: {available}.") from error
    return result


def dump_flags_text(flags: DumpFlags) -> str:
    if flags == DumpFlags.NONE:
        return "none"
    return ",".join(name for name, flag in _FLAG_NAMES.items() if name != "nothing" and flag and flags & flag)
