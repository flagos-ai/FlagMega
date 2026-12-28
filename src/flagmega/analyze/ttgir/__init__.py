# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Pinned Triton GPU IR (TTGIR) structural analysis slice."""

from flagmega.analyze.ttgir.evidence import (
    collect_ttgir_dumps,
    collect_ttgir_evidence,
    collect_ttgir_facts,
    program_symbols,
    require_matching_artifact,
    reuse_cached_ttgir,
    write_ttgir_evidence,
)
from flagmega.analyze.ttgir.parser import (
    TARGET_RE,
    WARPS_RE,
    ConvertLayoutOp,
    parse_convert_layouts,
    supports_ttgir,
    triton_target,
)
from flagmega.analyze.ttgir.render import (
    TTGIR_SUBJECT,
    register,
    render_ttgir_report,
    ttgir_subject,
)
from flagmega.analyze.ttgir.rules import TTGIR_PACK
from flagmega.analyze.ttgir.schema import (
    TTGIR_SCHEMA,
    TtgirDump,
    TtgirEntry,
    TtgirEvidence,
    TtgirFacts,
    TtgirProgramFacts,
)

__all__ = [
    "TARGET_RE",
    "TTGIR_PACK",
    "TTGIR_SCHEMA",
    "TTGIR_SUBJECT",
    "WARPS_RE",
    "ConvertLayoutOp",
    "TtgirDump",
    "TtgirEntry",
    "TtgirEvidence",
    "TtgirFacts",
    "TtgirProgramFacts",
    "collect_ttgir_dumps",
    "collect_ttgir_evidence",
    "collect_ttgir_facts",
    "parse_convert_layouts",
    "program_symbols",
    "register",
    "render_ttgir_report",
    "require_matching_artifact",
    "reuse_cached_ttgir",
    "supports_ttgir",
    "triton_target",
    "ttgir_subject",
    "write_ttgir_evidence",
]
