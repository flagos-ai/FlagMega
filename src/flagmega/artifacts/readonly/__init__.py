# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Readonly weight image packing, source-layout addressing, caching, and verification."""

from flagmega.abi.package.readonly_contract import (
    RDATA_CACHE_SCHEMA,
    RDATA_CHUNK_DIGEST_KIND,
    RDATA_COMPOSITE_DIGEST_KINDS,
    RDATA_INDEX_SCHEMA,
    RDATA_INDEX_SCHEMA_V1,
    RDATA_INDEX_SCHEMA_V2,
    RDATA_INDEX_SCHEMA_V3,
    RDATA_MATERIALIZER_ABI,
    RDATA_SEGMENT_DIGEST_KIND,
    SOURCE_LAYOUT_DIGEST,
    SOURCE_LAYOUT_SCHEMA,
)
from flagmega.artifacts.readonly.cache_admission import rebind_rdata_cache_entry
from flagmega.artifacts.readonly.materialize import (
    iter_numpy_materialized_constant_assets,
    materialize_numpy_recipe,
)
from flagmega.artifacts.readonly.materialized_source import (
    VerifiedMaterializedSource,
    verify_materialized_source,
)
from flagmega.artifacts.readonly.reader import (
    read_rdata_index,
    register_section_verifiers,
    verify_rdata,
)
from flagmega.artifacts.readonly.relocation import relocate_readonly
from flagmega.artifacts.readonly.source_index import (
    component_layouts,
    content_digest,
    program_ranges,
    source_file,
    source_name,
    validate_source_layout,
)
from flagmega.artifacts.readonly.source_programs import build_program, prepare_programs
from flagmega.artifacts.readonly.writer import pack_rdata

__all__ = [
    "RDATA_CACHE_SCHEMA",
    "RDATA_CHUNK_DIGEST_KIND",
    "RDATA_COMPOSITE_DIGEST_KINDS",
    "RDATA_INDEX_SCHEMA",
    "RDATA_INDEX_SCHEMA_V1",
    "RDATA_INDEX_SCHEMA_V2",
    "RDATA_INDEX_SCHEMA_V3",
    "RDATA_MATERIALIZER_ABI",
    "RDATA_SEGMENT_DIGEST_KIND",
    "SOURCE_LAYOUT_DIGEST",
    "SOURCE_LAYOUT_SCHEMA",
    "VerifiedMaterializedSource",
    "build_program",
    "component_layouts",
    "content_digest",
    "iter_numpy_materialized_constant_assets",
    "materialize_numpy_recipe",
    "pack_rdata",
    "prepare_programs",
    "program_ranges",
    "read_rdata_index",
    "rebind_rdata_cache_entry",
    "register_section_verifiers",
    "relocate_readonly",
    "source_file",
    "source_name",
    "validate_source_layout",
    "verify_materialized_source",
    "verify_rdata",
]
