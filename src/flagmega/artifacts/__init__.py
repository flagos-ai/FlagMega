# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""FlagMega artifact container facade and default plugin registration."""

from __future__ import annotations

from flagmega.abi.package.readonly_contract import RDATA_INDEX_SCHEMA
from flagmega.artifacts.core.manifest import (
    ARTIFACT_SCHEMA,
    ARTIFACT_SCHEMA_V3,
    ArtifactSection,
    module_abi,
)
from flagmega.artifacts.core.registry import (
    DEFAULT_ARTIFACT_FORMATS,
    DEFAULT_SECTION_VERIFIERS,
    DEFAULT_SERVE_ASSETS,
    DEFAULT_SERVE_BACKENDS,
)
from flagmega.artifacts.expert_bank import register_expert_bank_serve_assets
from flagmega.artifacts.host_staging import register_host_staging_serve_assets
from flagmega.artifacts.package.reader import (
    ARTIFACT_VERSION,
    load_artifact,
    verify_artifact,
    verify_multi_bucket_artifact,
)
from flagmega.artifacts.readonly.cache_admission import rebind_rdata_cache_entry
from flagmega.artifacts.readonly.reader import (
    read_rdata_index,
    register_section_verifiers,
    verify_rdata,
)
from flagmega.artifacts.readonly.writer import pack_rdata
from flagmega.artifacts.serve import (
    SERVE_ARTIFACT_SCHEMA,
    ServeExportResult,
    register_serve_defaults,
    verify_serve_artifact,
)
from flagmega.artifacts.speculative.dflash2 import register_serve_assets


def _register_builtin_plugins() -> None:
    register_section_verifiers(DEFAULT_SECTION_VERIFIERS)
    register_serve_defaults(
        formats=DEFAULT_ARTIFACT_FORMATS,
        backends=DEFAULT_SERVE_BACKENDS,
    )
    register_expert_bank_serve_assets(DEFAULT_SERVE_ASSETS)
    register_host_staging_serve_assets(DEFAULT_SERVE_ASSETS)
    register_serve_assets(DEFAULT_SERVE_ASSETS)


_register_builtin_plugins()


def __getattr__(name: str):
    if name in {"write_artifact", "write_multi_bucket_artifact"}:
        from flagmega.artifacts.package import writer

        value = getattr(writer, name)
        globals()[name] = value
        return value
    if name == "refresh_artifact_codegen":
        from flagmega.artifacts.package import refresh

        value = getattr(refresh, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "ARTIFACT_SCHEMA",
    "ARTIFACT_SCHEMA_V3",
    "ARTIFACT_VERSION",
    "RDATA_INDEX_SCHEMA",
    "SERVE_ARTIFACT_SCHEMA",
    "ArtifactSection",
    "ServeExportResult",
    "load_artifact",
    "module_abi",
    "pack_rdata",
    "read_rdata_index",
    "rebind_rdata_cache_entry",
    "refresh_artifact_codegen",
    "verify_artifact",
    "verify_multi_bucket_artifact",
    "verify_rdata",
    "verify_serve_artifact",
    "write_artifact",
    "write_multi_bucket_artifact",
]
