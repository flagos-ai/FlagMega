# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Fused residual RMSNorm and Q8_1 activation preparation."""

from .add_rms_norm_q8_prepare import WIDTH, activation_types, q8_type
from .norm_q8_symbols import ENTRY_SYMBOLS, native_norm_entry
from .norm_q8_types import (
    activation_geometry,
    complete_operands,
    normalize_rms_q8_attrs,
    q8_effect,
    q8_result,
    scale_matches_width,
    scale_types,
    stats_type,
)

__all__ = [
    "ENTRY_SYMBOLS", "WIDTH", "activation_geometry", "activation_types", "complete_operands",
    "native_norm_entry", "normalize_rms_q8_attrs", "q8_effect", "q8_result", "q8_type",
    "scale_matches_width", "scale_types", "stats_type",
]
