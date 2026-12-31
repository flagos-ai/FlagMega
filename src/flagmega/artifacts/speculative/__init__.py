# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Speculative decoding asset slice for serve artifact bundles."""

from flagmega.artifacts.speculative.dflash2 import (
    DFLASH2_SERVE_ASSET_PLUGIN,
    add_dflash2_assets,
    is_compiled_dflash2_artifact,
    register_serve_assets,
    speculative_files,
)

__all__ = [
    "DFLASH2_SERVE_ASSET_PLUGIN",
    "add_dflash2_assets",
    "is_compiled_dflash2_artifact",
    "register_serve_assets",
    "speculative_files",
]
