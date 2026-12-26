# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Source snapshots and byte-address programs for readonly tensor views.

No numeric operation is deferred. A program composes contiguous checkpoint
bytes, a concat and representation-preserving views with the existing dense
chip/block ABI. The device loader fuses this address map with host-to-device
transfer, avoiding both compiler-side reordering and an intermediate image."""

from __future__ import annotations

from flagmega.artifacts.manifest import hash_file as hash_file
from flagmega.artifacts.sources.expert_pack import expert_bank_request as expert_bank_request
from flagmega.artifacts.sources.expert_pack import expert_pack_identity as expert_pack_identity
from flagmega.artifacts.sources.expert_pack import expert_pack_pins as expert_pack_pins
from flagmega.artifacts.sources.expert_pack import nvfp4_bank_tables as nvfp4_bank_tables
from flagmega.artifacts.sources.expert_pack import pack_modelopt_expert_bank as pack_modelopt_expert_bank
from flagmega.artifacts.sources.expert_pack import placement_binding_sha256 as placement_binding_sha256
from flagmega.artifacts.sources.expert_pack import select_ranked_experts as select_ranked_experts
from flagmega.artifacts.sources.expert_pack import verify_expert_pack_pins as verify_expert_pack_pins
from flagmega.artifacts.sources.expert_pack_assets import read_expert_bank_assets as read_expert_bank_assets
from flagmega.artifacts.sources.expert_pack_assets import snapshot_expert_bank as snapshot_expert_bank
from flagmega.artifacts.sources.expert_pack_assets import verify_expert_bank_assets as verify_expert_bank_assets
from flagmega.artifacts.sources.expert_pack_validation import (
    _verify_ranked_expert_offsets as _verify_ranked_expert_offsets,
)
from flagmega.artifacts.sources.expert_pack_validation import validate_expert_bank_tables as validate_expert_bank_tables
from flagmega.artifacts.sources.source_contract import EXPERT_BANK_FILES as EXPERT_BANK_FILES
from flagmega.artifacts.sources.source_contract import EXPERT_IMAGE_ROOTS as EXPERT_IMAGE_ROOTS
from flagmega.artifacts.sources.source_contract import EXPERT_PACK_SCHEMA as EXPERT_PACK_SCHEMA
from flagmega.artifacts.sources.source_contract import PLACEMENT_RESIDENT_COUNT as PLACEMENT_RESIDENT_COUNT
from flagmega.artifacts.sources.source_contract import PLACEMENT_RULE as PLACEMENT_RULE
from flagmega.artifacts.sources.source_contract import RANKED_EXPERT_PACK_SCHEMA as RANKED_EXPERT_PACK_SCHEMA
from flagmega.artifacts.sources.source_contract import ROUTE_PROFILE_HASH_KEYS as ROUTE_PROFILE_HASH_KEYS
from flagmega.artifacts.sources.source_contract import ROUTE_PROFILE_SCHEMA as ROUTE_PROFILE_SCHEMA
from flagmega.artifacts.sources.source_contract import SOURCE_LAYOUT_DIGEST as SOURCE_LAYOUT_DIGEST
from flagmega.artifacts.sources.source_contract import SOURCE_LAYOUT_SCHEMA as SOURCE_LAYOUT_SCHEMA
from flagmega.artifacts.sources.source_index import _verify_layout_programs as _verify_layout_programs
from flagmega.artifacts.sources.source_index import canonical_json as canonical_json
from flagmega.artifacts.sources.source_index import component_layouts as component_layouts
from flagmega.artifacts.sources.source_index import content_digest as content_digest
from flagmega.artifacts.sources.source_index import json_sha256 as json_sha256
from flagmega.artifacts.sources.source_index import program_ranges as program_ranges
from flagmega.artifacts.sources.source_index import source_file as source_file
from flagmega.artifacts.sources.source_index import source_name as source_name
from flagmega.artifacts.sources.source_index import strict_json_loads as strict_json_loads
from flagmega.artifacts.sources.source_index import validate_source_layout as validate_source_layout
from flagmega.artifacts.sources.source_programs import build_program as build_program
from flagmega.artifacts.sources.source_programs import prepare_programs as prepare_programs
from flagmega.ir.bufferization.contracts import expert_pack_layer_encodings as expert_pack_layer_encodings
