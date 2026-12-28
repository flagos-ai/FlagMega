# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""NVIDIA Triton cache (cubin/PTX/SASS) static microarchitecture analysis slice."""

from flagmega.analyze.cubin.collector import (
    CUBIN_SCHEMA,
    CubinFacts,
    CubinProgramFacts,
    collect_cubin_facts,
    estimate_occupancy,
    load_cubin_evidence,
    write_cubin_evidence,
)
from flagmega.analyze.cubin.render import (
    CUBIN_SUBJECT,
    cubin_subject,
    register,
    render_cubin_report,
)
from flagmega.analyze.cubin.rules import CUBIN_PACK

__all__ = [
    "CUBIN_PACK",
    "CUBIN_SCHEMA",
    "CUBIN_SUBJECT",
    "CubinFacts",
    "CubinProgramFacts",
    "collect_cubin_facts",
    "cubin_subject",
    "estimate_occupancy",
    "load_cubin_evidence",
    "register",
    "render_cubin_report",
    "write_cubin_evidence",
]
