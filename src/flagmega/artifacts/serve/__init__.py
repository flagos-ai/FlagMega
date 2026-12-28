# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Serve-only binary artifact format (flagmega.serve-artifact/v1)."""

from flagmega.artifacts.core.registry import (
    DEFAULT_ARTIFACT_FORMATS,
    DEFAULT_SERVE_BACKENDS,
    ArtifactFormatRegistry,
    ServeBackendRegistry,
)
from flagmega.artifacts.core.types import VerifiedCppProgram, VerifiedCppProgramBundle
from flagmega.artifacts.serve.backends.cpp.pack import (
    CPP_SERVE_BACKEND_PLUGIN,
    extend_cpp_serve_bundle,
    register_cpp_serve_backend,
)
from flagmega.artifacts.serve.backends.cpp.verify import _is_riscv_elf_header
from flagmega.artifacts.serve.backends.triton import (
    TRITON_SERVE_BACKEND_PLUGIN,
    register_triton_serve_backend,
)
from flagmega.artifacts.serve.manifest import (
    SERVE_ARTIFACT_SCHEMA,
    ServeBufferPlanProxy,
    ServeExportResult,
    ServeIRModuleProxy,
)
from flagmega.artifacts.serve.pack import write_serve_artifact
from flagmega.artifacts.serve.program import (
    _SERVE_IR_METADATA_KEYS,
    _extract_serve_ir_and_plan,
    _sanitize_host_staging_tables,
    _strip_codegen_for_serve,
)
from flagmega.artifacts.serve.rdata import (
    _verify_source_rdata_for_split,
    materialize_dense_rdata,
)
from flagmega.artifacts.serve.verify import (
    register_serve_format,
    verify_serve_artifact,
    verify_serve_file_entries,
)


def register_serve_defaults(
    *,
    formats: ArtifactFormatRegistry | None = None,
    backends: ServeBackendRegistry | None = None,
) -> None:
    register_triton_serve_backend(backends if backends is not None else DEFAULT_SERVE_BACKENDS)
    register_cpp_serve_backend(backends if backends is not None else DEFAULT_SERVE_BACKENDS)
    register_serve_format(formats if formats is not None else DEFAULT_ARTIFACT_FORMATS)


__all__ = [
    "CPP_SERVE_BACKEND_PLUGIN",
    "SERVE_ARTIFACT_SCHEMA",
    "TRITON_SERVE_BACKEND_PLUGIN",
    "ServeBufferPlanProxy",
    "ServeExportResult",
    "ServeIRModuleProxy",
    "VerifiedCppProgram",
    "VerifiedCppProgramBundle",
    "_SERVE_IR_METADATA_KEYS",
    "_extract_serve_ir_and_plan",
    "_is_riscv_elf_header",
    "_sanitize_host_staging_tables",
    "_strip_codegen_for_serve",
    "_verify_source_rdata_for_split",
    "extend_cpp_serve_bundle",
    "materialize_dense_rdata",
    "register_cpp_serve_backend",
    "register_serve_defaults",
    "register_serve_format",
    "register_triton_serve_backend",
    "verify_serve_artifact",
    "verify_serve_file_entries",
    "write_serve_artifact",
]
