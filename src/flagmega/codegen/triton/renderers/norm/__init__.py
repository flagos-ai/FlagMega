# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from flagmega.codegen.triton.renderers.norm.l2_normalization import l2_normalization_call

from .norm import _rms_norm_call

__all__ = [
    "_rms_norm_call",
    "l2_normalization_call",
]
