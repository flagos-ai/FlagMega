# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""MoE / NVFP4 expert bank packing, snapshotting, and verification slice."""

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from flagmega.artifacts.core.registry import ServeAssetPlugin, ServeAssetRegistry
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
    "EXPERT_BANK_SERVE_ASSET_PLUGIN",
    "register_expert_bank_serve_assets",
]


def _copy_expert_bank_serve_assets(
    src_root: Path,
    dst_root: Path,
    manifest: Mapping[str, Any],
    files: dict[str, dict[str, Any]],
    record_asset: Any,
) -> None:
    bank = manifest.get("expert_bank")
    if not isinstance(bank, Mapping):
        return
    for key in ("packing_manifest", "manifest"):
        if isinstance(bank.get(key), str):
            record_asset(src_root, dst_root, files, bank[key], bank.get("manifest_sha256"))
    for root_desc in (bank.get("roots") or {}).values():
        if isinstance(root_desc, Mapping) and isinstance(root_desc.get("path"), str):
            record_asset(src_root, dst_root, files, root_desc["path"], root_desc.get("sha256"))


EXPERT_BANK_SERVE_ASSET_PLUGIN = ServeAssetPlugin(
    name="expert_bank",
    required_files=lambda _manifest: (),
    copy_shared_assets=_copy_expert_bank_serve_assets,
    manifest_key="expert_bank",
)


def register_expert_bank_serve_assets(registry: ServeAssetRegistry) -> None:
    registry.register(EXPERT_BANK_SERVE_ASSET_PLUGIN)
