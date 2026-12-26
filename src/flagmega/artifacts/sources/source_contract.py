# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Source-backed readonly and expert pack descriptor constants."""

SOURCE_LAYOUT_SCHEMA = "flagmega.rdata-index/v5"

SOURCE_LAYOUT_DIGEST = "sha256-source-layout/v1"

EXPERT_PACK_SCHEMA = "flagmega.r000-expert-bank/v1"

RANKED_EXPERT_PACK_SCHEMA = "flagmega.r000-expert-bank/v2"

ROUTE_PROFILE_SCHEMA = "flagmega.r004.route-profile/v1"

PLACEMENT_RULE = "per_layer_frequency_swaps"

PLACEMENT_RESIDENT_COUNT = 206

ROUTE_PROFILE_HASH_KEYS = (
    "gguf_sha256", "corpus_manifest_sha256", "settings_sha256", "token_stream_manifest_sha256",
    "route_observations_sha256", "counts_sha256",
)

EXPERT_BANK_FILES = {
    "resident_base": "resident.bin",
    "cold_mapped_base": "cold.bin",
    "layer_desc": "layer_desc.bin",
    "expert_offsets": "expert_offsets.bin",
    "iq3s_grid": "iq3s_grid.bin",
}

EXPERT_IMAGE_ROOTS = ("resident_base", "cold_mapped_base")

_RANKED_FILE_LAYOUT = {
    "resident.bin": (12_246_564_864, None),
    "cold.bin": (2_972_467_200, None),
    "layer_desc.bin": (5_760, [40, 18]),
    "expert_offsets.bin": (163_840, [40, 256, 2]),
}

_RANKED_PACK_FIELDS = frozenset({
    "schema", "source", "model", "placement", "component_order", "expert_image_transform",
    "image_order", "alignment_bytes", "stage", "files", "layer_desc_fields", "component_fields",
    "expert_offsets_fields", "tier_begins_relative_to", "expert_offsets_relative_to",
    "layers", "proofs", "identity", "placement_binding_sha256",
})
