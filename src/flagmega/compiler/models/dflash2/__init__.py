# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Generic DFlash2 drafter model importer (High-Level IR)."""

from flagmega.compiler.core.importer.core.registry import ModelImporterRegistry, ModelImporterSpec
from flagmega.compiler.models.dflash2.assets import save_dspark_head_assets
from flagmega.compiler.models.dflash2.config import DFlash2Config as DFlash2Config
from flagmega.compiler.models.dflash2.importer import DFlash2Importer as DFlash2Importer
from flagmega.compiler.models.dflash2.quantize import (
    quantize_dflash2_checkpoint_q8_0 as quantize_dflash2_checkpoint_q8_0,
)
from flagmega.compiler.models.dflash2.quantize import quantize_group32_int8 as quantize_group32_int8


def register_importers(registry: ModelImporterRegistry) -> None:
    registry.register(ModelImporterSpec(
        "dflash2",
        frozenset({"DFlash2DraftModel", "Qwen3DSparkModel"}),
        frozenset({"dflash2"}),
        lambda source, layer, revision, **options: DFlash2Importer(source, revision=revision).import_module(),
        lambda source, revision, **options: DFlash2Importer(source, revision=revision).import_module(),
        shared_model_types=frozenset({"qwen3"}),
    ))


__all__ = [
    "DFlash2Config",
    "DFlash2Importer",
    "quantize_dflash2_checkpoint_q8_0",
    "quantize_group32_int8",
    "register_importers",
    "save_dspark_head_assets",
]
