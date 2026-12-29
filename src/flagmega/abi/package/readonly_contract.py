# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Pure wire-schema constants for readonly images, source layouts, and expert packs."""

from __future__ import annotations

SOURCE_LAYOUT_SCHEMA = "flagmega.rdata-index/v5"
SOURCE_LAYOUT_DIGEST = "sha256-source-layout/v1"

RDATA_INDEX_SCHEMA = "flagmega.rdata-index/v4"
RDATA_INDEX_SCHEMA_V3 = "flagmega.rdata-index/v3"
RDATA_INDEX_SCHEMA_V2 = "flagmega.rdata-index/v2"
# v1 lacks ``segment_sha256``. Such an image can only be verified whole.
RDATA_INDEX_SCHEMA_V1 = "flagmega.rdata-index/v1"

SUPPORTED_RDATA_INDEX_SCHEMAS = frozenset(
    {
        SOURCE_LAYOUT_SCHEMA,
        RDATA_INDEX_SCHEMA,
        RDATA_INDEX_SCHEMA_V3,
        RDATA_INDEX_SCHEMA_V2,
        RDATA_INDEX_SCHEMA_V1,
    }
)

RDATA_SEGMENT_DIGEST_KIND = "sha256-segments/v1"
RDATA_CHUNK_DIGEST_KIND = "sha256-chunks/v1"
RDATA_COMPOSITE_DIGEST_KINDS = frozenset(
    {
        RDATA_SEGMENT_DIGEST_KIND,
        RDATA_CHUNK_DIGEST_KIND,
        SOURCE_LAYOUT_DIGEST,
    }
)

RDATA_CACHE_SCHEMA = "flagmega.rdata-cache/v2"
# Writer scheduling, mappings and digest metadata do not change packed bytes.
# Keep the physical materializer ABI stable so verified v3 cache images remain
# reusable; the reader independently versions and validates index formats.
RDATA_MATERIALIZER_ABI = "flagmega.readonly-materialization/v3"

EXPERT_PACK_SCHEMA = "flagmega.r000-expert-bank/v1"
RANKED_EXPERT_PACK_SCHEMA = "flagmega.r000-expert-bank/v2"
ROUTE_PROFILE_SCHEMA = "flagmega.r004.route-profile/v1"

PLACEMENT_RULE = "per_layer_frequency_swaps"
PLACEMENT_RESIDENT_COUNT = 206

ROUTE_PROFILE_HASH_KEYS = (
    "gguf_sha256",
    "corpus_manifest_sha256",
    "settings_sha256",
    "token_stream_manifest_sha256",
    "route_observations_sha256",
    "counts_sha256",
)

EXPERT_BANK_FILES = {
    "resident_base": "resident.bin",
    "cold_mapped_base": "cold.bin",
    "layer_desc": "layer_desc.bin",
    "expert_offsets": "expert_offsets.bin",
    "iq3s_grid": "iq3s_grid.bin",
}

EXPERT_IMAGE_ROOTS = ("resident_base", "cold_mapped_base")

__all__ = [
    "EXPERT_BANK_FILES",
    "EXPERT_IMAGE_ROOTS",
    "EXPERT_PACK_SCHEMA",
    "PLACEMENT_RESIDENT_COUNT",
    "PLACEMENT_RULE",
    "RANKED_EXPERT_PACK_SCHEMA",
    "RDATA_CACHE_SCHEMA",
    "RDATA_CHUNK_DIGEST_KIND",
    "RDATA_COMPOSITE_DIGEST_KINDS",
    "RDATA_INDEX_SCHEMA",
    "RDATA_INDEX_SCHEMA_V1",
    "RDATA_INDEX_SCHEMA_V2",
    "RDATA_INDEX_SCHEMA_V3",
    "RDATA_MATERIALIZER_ABI",
    "RDATA_SEGMENT_DIGEST_KIND",
    "ROUTE_PROFILE_HASH_KEYS",
    "ROUTE_PROFILE_SCHEMA",
    "SOURCE_LAYOUT_DIGEST",
    "SOURCE_LAYOUT_SCHEMA",
    "SUPPORTED_RDATA_INDEX_SCHEMAS",
]
