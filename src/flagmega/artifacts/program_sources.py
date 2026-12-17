# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Validate the source files and exported entries of a Triton package."""

from __future__ import annotations

from flagmega.abi.program_contracts import (
    LEGACY_PROGRAM_SOURCE_LAYOUT as LEGACY_PROGRAM_SOURCE_LAYOUT,
    PROGRAM_SOURCE_LAYOUT as PROGRAM_SOURCE_LAYOUT,
    PROGRAM_SOURCE_KIND as PROGRAM_SOURCE_KIND,
    program_source_records as program_source_records,
    program_source_section_name as program_source_section_name,
    verify_program_source_sections as verify_program_source_sections,
)
