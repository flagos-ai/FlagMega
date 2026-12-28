# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""MoE / NVFP4 expert bank packing, snapshotting, and verification slice."""

from flagmega.artifacts.expert_bank.assets import (
    read_expert_bank_assets,
    snapshot_expert_bank,
    verify_expert_bank_assets,
)
from flagmega.artifacts.expert_bank.pack import pack_modelopt_expert_bank
from flagmega.artifacts.expert_bank.schema import (
    EXPERT_BANK_FILES,
    EXPERT_IMAGE_ROOTS,
    EXPERT_PACK_SCHEMA,
    PLACEMENT_RESIDENT_COUNT,
    PLACEMENT_RULE,
    RANKED_EXPERT_PACK_SCHEMA,
    ROUTE_PROFILE_HASH_KEYS,
    ROUTE_PROFILE_SCHEMA,
    expert_bank_request,
    expert_pack_identity,
    expert_pack_layer_encodings,
    expert_pack_pins,
    nvfp4_bank_tables,
    placement_binding_sha256,
    select_ranked_experts,
    verify_expert_pack_pins,
)
from flagmega.artifacts.expert_bank.validation import (
    _verify_ranked_expert_offsets,
    validate_expert_bank_tables,
)

__all__ = [
    "EXPERT_BANK_FILES",
    "EXPERT_IMAGE_ROOTS",
    "EXPERT_PACK_SCHEMA",
    "PLACEMENT_RESIDENT_COUNT",
    "PLACEMENT_RULE",
    "RANKED_EXPERT_PACK_SCHEMA",
    "ROUTE_PROFILE_HASH_KEYS",
    "ROUTE_PROFILE_SCHEMA",
    "_verify_ranked_expert_offsets",
    "expert_bank_request",
    "expert_pack_identity",
    "expert_pack_layer_encodings",
    "expert_pack_pins",
    "nvfp4_bank_tables",
    "pack_modelopt_expert_bank",
    "placement_binding_sha256",
    "read_expert_bank_assets",
    "select_ranked_experts",
    "snapshot_expert_bank",
    "validate_expert_bank_tables",
    "verify_expert_bank_assets",
    "verify_expert_pack_pins",
]
