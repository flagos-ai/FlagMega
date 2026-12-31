# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Host-staged n-gram / PLE table packaging and verification slice."""

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from flagmega.artifacts.core.registry import ServeAssetPlugin, ServeAssetRegistry
from flagmega.artifacts.host_staging.q8_0 import snapshot_q8_0_table
from flagmega.artifacts.host_staging.staging import (
    HOST_STAGING_SCHEMA,
    HOST_STAGING_SOURCE_KIND,
    pack_host_staging,
    verify_host_staging,
    verify_host_staging_abi,
    verify_host_staging_payload,
)

__all__ = [
    "HOST_STAGING_SCHEMA",
    "HOST_STAGING_SOURCE_KIND",
    "pack_host_staging",
    "snapshot_q8_0_table",
    "verify_host_staging",
    "verify_host_staging_abi",
    "verify_host_staging_payload",
    "HOST_STAGING_SERVE_ASSET_PLUGIN",
    "register_host_staging_serve_assets",
]


def _copy_host_staging_serve_assets(
    src_root: Path,
    dst_root: Path,
    manifest: Mapping[str, Any],
    files: dict[str, dict[str, Any]],
    record_asset: Any,
) -> None:
    host_staging = manifest.get("host_staging")
    if not isinstance(host_staging, Mapping):
        return
    for source in host_staging.get("sources") or ():
        if isinstance(source, Mapping) and isinstance(source.get("path"), str):
            record_asset(src_root, dst_root, files, source["path"], source.get("sha256"))


HOST_STAGING_SERVE_ASSET_PLUGIN = ServeAssetPlugin(
    name="host_staging",
    required_files=lambda _manifest: (),
    copy_shared_assets=_copy_host_staging_serve_assets,
    manifest_key="host_staging",
)


def register_host_staging_serve_assets(registry: ServeAssetRegistry) -> None:
    registry.register(HOST_STAGING_SERVE_ASSET_PLUGIN)
