# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Minimal serve-only binary artifact format (flagmega.serve-artifact/v1).

Strips all compilation-only files (programs/*.py, buckets/*/ir/final.py,
final.script, package_abi.json, program_abi.json, assets/sources/) and bakes
source-composed rdata directly into a single flat assets/rdata.bin alongside
precompiled direct-launch cubins."""

from __future__ import annotations

from flagmega.artifacts.pack import _is_riscv_elf_header as _is_riscv_elf_header
from flagmega.artifacts.pack import write_serve_artifact as write_serve_artifact
from flagmega.artifacts.reader import VerifiedCppProgram, VerifiedCppProgramBundle
from flagmega.artifacts.serve_manifest import SERVE_ARTIFACT_SCHEMA as SERVE_ARTIFACT_SCHEMA
from flagmega.artifacts.serve_manifest import ServeBufferPlanProxy as ServeBufferPlanProxy
from flagmega.artifacts.serve_manifest import ServeExportResult as ServeExportResult
from flagmega.artifacts.serve_manifest import ServeIRModuleProxy as ServeIRModuleProxy
from flagmega.artifacts.serving.pack_cpp import extend_cpp_serve_bundle as extend_cpp_serve_bundle
from flagmega.artifacts.serving.serve_program import _SERVE_IR_METADATA_KEYS as _SERVE_IR_METADATA_KEYS
from flagmega.artifacts.serving.serve_program import _extract_serve_ir_and_plan as _extract_serve_ir_and_plan
from flagmega.artifacts.serving.serve_program import _sanitize_host_staging_tables as _sanitize_host_staging_tables
from flagmega.artifacts.serving.serve_program import _strip_codegen_for_serve as _strip_codegen_for_serve
from flagmega.artifacts.serving.serve_rdata import _verify_source_rdata_for_split as _verify_source_rdata_for_split
from flagmega.artifacts.serving.serve_rdata import materialize_dense_rdata as materialize_dense_rdata
from flagmega.artifacts.verify import verify_serve_artifact as verify_serve_artifact
from flagmega.artifacts.verify import verify_serve_file_entries as verify_serve_file_entries

__all__ = [
    "SERVE_ARTIFACT_SCHEMA",
    "ServeBufferPlanProxy",
    "ServeExportResult",
    "ServeIRModuleProxy",
    "VerifiedCppProgram",
    "VerifiedCppProgramBundle",
    "extend_cpp_serve_bundle",
    "materialize_dense_rdata",
    "verify_serve_artifact",
    "verify_serve_file_entries",
    "write_serve_artifact",
]
