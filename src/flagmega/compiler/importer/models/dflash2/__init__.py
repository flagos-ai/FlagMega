# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Generic DFlash2 drafter model importer (High-Level IR)."""

from flagmega.compiler.importer.models.dflash2.config import DFlash2Config as DFlash2Config
from flagmega.compiler.importer.models.dflash2.importer import DFlash2Importer as DFlash2Importer
from flagmega.compiler.importer.models.dflash2.quantize import (
    quantize_dflash2_checkpoint_q8_0 as quantize_dflash2_checkpoint_q8_0,
)
from flagmega.compiler.importer.models.dflash2.quantize import quantize_group32_int8 as quantize_group32_int8

__all__ = [
    "DFlash2Config",
    "DFlash2Importer",
    "quantize_dflash2_checkpoint_q8_0",
    "quantize_group32_int8",
]
