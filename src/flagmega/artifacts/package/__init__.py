# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Executable and compiler-IR artifact package reader, writer, and codegen refresh."""

from flagmega.artifacts.package.contracts import (
    ARTIFACT_VERSION,
    ARTIFACT_VERSION_V3,
    PACKAGE_ABI_SECTION,
    verify_executable,
)
from flagmega.artifacts.package.multi_bucket import (
    MULTI_BUCKET_ABI_SCHEMA,
    MULTI_BUCKET_ABI_SECTION,
    bucket_path,
)
from flagmega.artifacts.package.reader import (
    VerifiedBucket,
    VerifiedCppProgram,
    VerifiedCppProgramBundle,
    VerifiedMultiBucketPackage,
    _read_artifact,
    load_artifact,
    read_artifact_manifest,
    verify_artifact,
    verify_multi_bucket_artifact,
)
from flagmega.artifacts.package.refresh import refresh_artifact_codegen
from flagmega.artifacts.package.triton_source import verify_triton_source
from flagmega.artifacts.package.writer import write_artifact, write_multi_bucket_artifact

__all__ = [
    "ARTIFACT_VERSION",
    "ARTIFACT_VERSION_V3",
    "MULTI_BUCKET_ABI_SCHEMA",
    "MULTI_BUCKET_ABI_SECTION",
    "PACKAGE_ABI_SECTION",
    "VerifiedBucket",
    "VerifiedCppProgram",
    "VerifiedCppProgramBundle",
    "VerifiedMultiBucketPackage",
    "_read_artifact",
    "bucket_path",
    "load_artifact",
    "read_artifact_manifest",
    "refresh_artifact_codegen",
    "verify_artifact",
    "verify_executable",
    "verify_multi_bucket_artifact",
    "verify_triton_source",
    "write_artifact",
    "write_multi_bucket_artifact",
]
