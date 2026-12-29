# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Generic artifact container core: manifests, JSON/file primitives, and extension registries."""

from flagmega.artifacts.core.files import (
    link_or_copy,
    paths_overlap,
    verify_file_entries,
)
from flagmega.artifacts.core.json_utils import (
    canonical_json,
    json_sha256,
    strict_json_loads,
)
from flagmega.artifacts.core.manifest import (
    ARTIFACT_SCHEMA,
    ARTIFACT_SCHEMA_V3,
    ArtifactSection,
    bucket_path,
    hash_file,
    module_abi,
    parse_sections,
    record_section,
    require_sections,
    resolve_artifact_path,
    section_map,
    verify_sections,
    write_json_atomic,
)
from flagmega.artifacts.core.registry import (
    DEFAULT_ARTIFACT_FORMATS,
    DEFAULT_SECTION_VERIFIERS,
    DEFAULT_SERVE_ASSETS,
    DEFAULT_SERVE_BACKENDS,
    ArtifactFormatHandler,
    ArtifactFormatRegistry,
    SectionVerifier,
    SectionVerifierRegistry,
    ServeAssetPlugin,
    ServeAssetRegistry,
    ServeBackendPlugin,
    ServeBackendRegistry,
)
from flagmega.artifacts.core.types import (
    VerifiedBucket,
    VerifiedCppProgram,
    VerifiedCppProgramBundle,
    VerifiedMultiBucketPackage,
)
from flagmega.artifacts.core.verification import (
    remember_snapshot_digest,
    verified_source_digest,
)

__all__ = [
    "ARTIFACT_SCHEMA",
    "ARTIFACT_SCHEMA_V3",
    "DEFAULT_ARTIFACT_FORMATS",
    "DEFAULT_SECTION_VERIFIERS",
    "DEFAULT_SERVE_ASSETS",
    "DEFAULT_SERVE_BACKENDS",
    "ArtifactFormatHandler",
    "ArtifactFormatRegistry",
    "ArtifactSection",
    "SectionVerifier",
    "SectionVerifierRegistry",
    "ServeAssetPlugin",
    "ServeAssetRegistry",
    "ServeBackendPlugin",
    "ServeBackendRegistry",
    "VerifiedBucket",
    "VerifiedCppProgram",
    "VerifiedCppProgramBundle",
    "VerifiedMultiBucketPackage",
    "bucket_path",
    "canonical_json",
    "hash_file",
    "json_sha256",
    "link_or_copy",
    "module_abi",
    "parse_sections",
    "paths_overlap",
    "record_section",
    "remember_snapshot_digest",
    "require_sections",
    "resolve_artifact_path",
    "section_map",
    "strict_json_loads",
    "verified_source_digest",
    "verify_file_entries",
    "verify_sections",
    "write_json_atomic",
]
